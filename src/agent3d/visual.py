"""Bounded visual editing jobs. Only Studio's accept operation may publish."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from agent3d.desk import HERE, require
from agent3d.assembly import execute_scene, solve
from agent3d.multiview import (
    ORTHO_VIEWS,
    VIEW_TITLES,
    analyze_discrepancies,
    extract_mask,
    normalize_references,
    reconstruct_multiview,
)
from agent3d.planner import providers
from agent3d.silhouette import cuts, profile, reconstruct, score

jobs = {}
guard = threading.Lock()


class Aborted(Exception):
    pass


class Job:
    def __init__(self, root, expected, data):
        self.root = root
        self.expected = expected
        self.data = data
        self.id = uuid.uuid4().hex
        self.cancel = threading.Event()
        self.status = "running"
        self.events = []
        self.result = None
        self.started = time.monotonic()
        self.process = None

    def check(self):
        if self.cancel.is_set():
            raise Aborted()
        require(time.monotonic() - self.started < 420, "Превышено время выполнения")

    def event(self, text):
        self.check()
        self.events.append(text)

    def state(self):
        return {
            "status": self.status,
            "events": self.events.copy(),
            "result": self.result,
        }

    def command(self, args, payload=None):
        self.check()
        p = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            text=True,
        )
        self.process = p
        start = time.monotonic()
        try:
            while True:
                self.check()
                require(time.monotonic() - start < 155, "Превышено время шага")
                try:
                    out, err = p.communicate(payload, timeout=0.25)
                    require(p.returncode == 0, (err or out)[-350:] or "Сбой процесса")
                    return out
                except subprocess.TimeoutExpired:
                    payload = None
        finally:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
            self.process = None

    def run(self, studio):
        try:
            self.compute(studio)
            self.status = "ready"
        except Aborted:
            self.status = "cancelled"
        except Exception as exc:  # noqa: BLE001
            self.events.append(str(exc)[-500:])
            self.status = "error"
        finally:
            self.data = {}

    def compute(self, studio):
        data = self.data
        entries = studio.history(self.root)
        require(len(entries) == self.expected, "Stale revision")
        base = entries[-1]["spec"]
        kind = data["provider"]
        local = kind == "silhouette"
        require(
            local or kind in providers() and kind != "local",
            "Выберите мультимодальную модель",
        )
        limit = data.get("limit", 3)
        require(type(limit) == int and 1 <= limit <= 5, "Лимит от 1 до 5")
        cost = data.get("cost", 0)
        budget = data.get("budget", 0)
        require(
            all(type(v) in (float, int) and 0 <= v <= 10000 for v in [cost, budget]),
            "Некорректная оценка стоимости",
        )
        if not local and budget:
            require(cost > 0, "Задайте оценку цены одного запроса")
            limit = min(limit, int((budget + 1e-9) / cost))
            require(limit > 0, "Бюджет меньше одного запроса")
        task = data["text"].strip()
        require(len(task) <= 2500, "Запрос длиннее 2500 символов")
        self.event(f"Лимит шагов · {limit}")
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            ref_map = normalize_references(data)
            ref_labels = list(ref_map.keys())
            ref_paths = []
            for key, blob in ref_map.items():
                ref_file = folder / f"ref_{key}.png"
                ref_file.write_bytes(blob)
                ref_paths.append(str(ref_file))
            ortho_refs = [k for k in ORTHO_VIEWS if k in ref_map]
            multi_offline = local and len(ortho_refs) >= 2
            if local:
                require(ortho_refs, "Добавьте фронтальное или ортогональное изображение")
                height = data.get("height", 1)
                require(
                    type(height) in (int, float) and 0.1 <= height <= 10,
                    "Высота от 0,1 до 10 м",
                )
                if multi_offline:
                    masks = {k: extract_mask(ref_map[k]) for k in ortho_refs}
                    scale_adj = {"x": 1.0, "y": 1.0, "z": 1.0}
                else:
                    primary_ref = ref_map[ortho_refs[0]]
                    target = profile(primary_ref)
                    edges = [0, 256]
                    cuts(target[0], [0] * 256, edges)
            else:
                require(task, "Опишите задачу")
                memory = entries[-1].get("memory", "")
                if memory:
                    task += "\nПредыдущий принятый план (контекст): " + memory[:320]
            current = base
            best = None
            error = ""
            views = []
            diff_paths = []
            last_diff = None
            scores = []
            for i in range(limit):
                self.event(
                    f"{i + 1}/{limit} · "
                    + (
                        "Реконструкция по видам"
                        if multi_offline
                        else "Анализ силуэта"
                        if local
                        else "Сравнение 4 ракурсов и расхождений"
                        if views
                        else "Планирование модели"
                    )
                )
                dest = folder / str(i)
                dest.mkdir()
                try:
                    if multi_offline:
                        eps_table = (0.026, 0.012, 0.006, 0.005, 0.004)
                        hole_table = (0.015, 0.006, 0.004, 0.004, 0.004)
                        eps_ratio = eps_table[min(i, len(eps_table) - 1)]
                        min_hole = hole_table[min(i, len(hole_table) - 1)]
                        doc, meta = reconstruct_multiview(
                            masks,
                            height,
                            eps_ratio=eps_ratio,
                            min_hole_ratio=min_hole,
                            scale_adj=scale_adj,
                        )
                        summary = (
                            f"Сложная форма · {len(meta['views'])} вида · "
                            f"{meta['wx'] * 1000:.0f}×{meta['wy'] * 1000:.0f}×{meta['hz'] * 1000:.0f} мм"
                        )
                    elif local:
                        doc = reconstruct(target, edges, height)
                        summary = f"Тело вращения · {len(edges) - 1} секций"
                    else:
                        args = {
                            "kind": kind,
                            "text": task,
                            "spec": current,
                            "selected": data.get("selected"),
                            "feedback": error,
                            "paths": ref_paths + views + diff_paths,
                            "review": bool(views),
                            "region": data.get("region"),
                            "ref_labels": ref_labels,
                            "diff_report": last_diff if views else None,
                        }
                        output = json.loads(
                            self.command(
                                [sys.executable, "-m", "agent3d.inference"],
                                json.dumps(args),
                            )
                        )
                        require(
                            "answer" in output, output.get("error", "Ошибка ответа")
                        )
                        doc, summary, delta = output["answer"]
                        if not delta and best:
                            self.event(summary)
                            break
                    self.event(summary)
                    self.event("Сборка и проверка геометрии")
                    with studio.lock:
                        self.check()
                        entry = execute_scene(dest, "apply", doc, 0, studio.engine)
                    self.event("Рендер · общий вид, верх, фронт, справа")
                    from agent3d.bob_views import render_views

                    render_views(dest / entry["file"], dest, draft=True)
                    view_keys = ("iso", "top", "front", "side")
                    images = [str(dest / (key + ".png")) for key in view_keys]
                    rendered_map = {
                        key: (dest / (key + ".png")).read_bytes() for key in view_keys
                    }
                    diff_report = None
                    diff_images = {}
                    new_diff_paths = []
                    if ref_map:
                        try:
                            diff_report, diff_images = analyze_discrepancies(
                                ref_map, rendered_map, geometry=entry.get("geometry")
                            )
                            for dk, dbytes in diff_images.items():
                                dp = dest / f"{dk}.png"
                                dp.write_bytes(dbytes)
                                new_diff_paths.append(str(dp))
                        except (ValueError, KeyError, ZeroDivisionError) as exc:
                            self.event("Сверка · " + str(exc)[:180])
                    metric = 0.0
                    if multi_offline and diff_report:
                        metric = diff_report["overall_iou"]
                        scores.append(round(metric, 5))
                        parts = ", ".join(
                            f"{VIEW_TITLES[v]} {info['iou']:.1%}"
                            for v, info in diff_report["views"].items()
                        )
                        self.event(f"Совпадение по {len(ortho_refs)} видам: {metric:.1%} ({parts})")
                        if diff_report["issues"]:
                            self.event("Расхождение · " + diff_report["issues"][0]["summary"])
                        # Adjust proportions slightly for next refinement step.
                        f_info = diff_report["views"].get("front")
                        s_info = diff_report["views"].get("side")
                        if f_info and abs(f_info["aspect_delta_pct"]) >= 2.0:
                            scale_adj["x"] /= 1.0 + f_info["aspect_delta_pct"] / 100.0
                        if s_info and abs(s_info["aspect_delta_pct"]) >= 2.0:
                            scale_adj["y"] /= 1.0 + s_info["aspect_delta_pct"] / 100.0
                    elif local:
                        rendered = profile(rendered_map["front"])[0]
                        metric = score(target[0], rendered)
                        scores.append(round(metric, 5))
                        self.event(f"Совпадение силуэта {metric:.1%}")
                    elif diff_report:
                        scores.append(round(diff_report["overall_iou"], 5))
                        self.event("Расхождения · " + diff_report["summary"])
                    if best is None or metric >= best[0]:
                        best = (
                            metric,
                            dest,
                            entry,
                            doc,
                            summary,
                            images,
                            rendered_map,
                            diff_report,
                            diff_images,
                        )
                    current = doc
                    views = images
                    diff_paths = new_diff_paths
                    last_diff = diff_report
                    error = ""
                    if multi_offline and metric >= 0.985:
                        break
                    if local and not multi_offline and (
                        metric >= 0.99 or not cuts(target[0], rendered, edges)
                    ):
                        break
                except (
                    ValueError,
                    RuntimeError,
                    TypeError,
                    KeyError,
                    IndexError,
                ) as exc:
                    error = str(exc).replace(str(folder), "preview")[-300:]
                    self.event("Замечание · " + error)
                    if (local and not multi_offline) or i + 1 == limit:
                        break
            require(best is not None, error or "Нет проверенного варианта")
            (
                metric,
                dest,
                entry,
                doc,
                summary,
                images,
                rendered_map,
                diff_report,
                diff_images,
            ) = best
            if local:
                summary += f" · IoU {metric:.1%}"
            old, new = solve(base), solve(doc)
            changes = sorted(
                n for n in old.keys() | new.keys() if old.get(n) != new.get(n)
            )
            if not changes and (
                base.get("rigs") != doc.get("rigs")
                or base.get("animation") != doc.get("animation")
            ):
                changes = ["animation"]
            require(changes, "Нет изменений")
            self.event("Подготовка проверенного варианта")
            with studio.lock:
                self.check()
                require(
                    len(studio.history(self.root)) == self.expected, "Stale revision"
                )
                glb = studio.export(dest, entry)
                tmp = tempfile.TemporaryDirectory()
                file = Path(tmp.name) / "candidate.glb"
                file.write_bytes((dest / entry["file"]).read_bytes())
                token = uuid.uuid4().hex
                self.check()
                if len(studio.pending) >= 12:
                    studio.remove(next(iter(studio.pending)))
                named_images = {**rendered_map, **diff_images}
                studio.pending[token] = {
                    "tmp": tmp,
                    "root": self.root,
                    "base": self.expected,
                    "file": file,
                    "spec": doc,
                    "sha256": entry["sha256"],
                    "actor": kind,
                    "blob": glb,
                    "memory": summary[:320],
                    "images": [Path(p).read_bytes() for p in images],
                    "named_images": named_images,
                }
                self.result = {
                    "token": token,
                    "summary": summary,
                    "changed": changes,
                    "removed": sorted(old.keys() - new.keys()),
                    "attempts": i + 1,
                    "scores": scores,
                    "estimate": 0 if local else round((i + 1) * cost, 4),
                    "views": ["iso", "top", "front", "side"],
                    "diff": diff_report,
                    "diff_views": list(diff_images.keys()),
                }


def handle(studio, root, action, expected, data):
    with guard:
        if action == "start":
            require(
                not any(
                    j.status == "running" and j.root == root for j in jobs.values()
                ),
                "Дождитесь остановки предыдущей задачи",
            )
            require(
                sum(j.status == "running" for j in jobs.values()) < 2,
                "Заняты оба исполнителя",
            )
            for k in list(jobs):
                if len(jobs) < 32:
                    break
                if jobs[k].status != "running":
                    del jobs[k]
            job = Job(root, expected, data)
            jobs[job.id] = job
            threading.Thread(target=job.run, args=(studio,), daemon=True).start()
            return {"id": job.id}
        job = jobs.get(data)
        require(job and job.root == root, "Задание не найдено")
        if action == "stop":
            job.cancel.set()
            with studio.lock:
                if job.result:
                    token = job.result["token"]
                    if token in studio.pending:
                        studio.remove(token)
                    job.result = None
                    job.status = "cancelled"
        return job.state()
