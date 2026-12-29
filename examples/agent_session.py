"""Generate a local, interactive agent diagnostics example from the lodge GLB."""

import shutil
import tempfile
from pathlib import Path

from lodge_photo import VIEWS

from agent3d import DEMOS
from agent3d.sdk import Scene


def main():
    folder = Path(__file__).resolve().parents[1] / "renders" / "agent_diagnostics"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td, Scene(td) as scene:
        source = DEMOS / "lodge"
        for name in ("assembly.json", "assembly-004.glb"):
            shutil.copyfile(source / name, Path(td) / name)
        with scene.session(expected=4) as draft:
            camera = VIEWS["deck"]
            frame = draft.preview(size=(960, 600), spp=12, camera=camera, passes=True, exr=True)
            print(draft.pixel(480, 300))
            print(draft.compare(folder.parent / "lodge_deck.png"))
            shutil.copyfile(draft.mask("cedar")["file"], folder / "mask.png")
            shutil.copyfile(draft.dashboard()["file"], folder / "index.html")
            for filename in frame["files"].values():
                shutil.copyfile(filename, folder / Path(filename).name)
            draft.update_material("cedar", roughness=0.38)
            draft.move_light(1, power=60)
            crop = draft.preview(
                size=(960, 600), region=(320, 160, 320, 320), spp=12, camera=camera
            )
            shutil.copyfile(crop["file"], folder / "region.png")
    print(folder / "index.html")


if __name__ == "__main__":
    main()
