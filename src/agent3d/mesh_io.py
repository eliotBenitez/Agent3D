"""Safe mesh importers (.obj, .stl, .glb) and GLB material builder with strict bounds."""

import base64
import re
import struct
from copy import deepcopy

from agent3d.desk import require
from agent3d.glb_tools import _weld_mesh, _world_matrices, extract_mesh_zup, read_glb
from agent3d.materials import resolve_material

MAX_IMPORT_VERTS = 2_000_000
MAX_IMPORT_FACES = 4_000_000
MAX_IMPORT_IMAGE_BYTES = 16_000_000
_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL)


def srgb_hex_to_linear_rgba(hx):
    hx = hx.lstrip("#")
    out = []
    for i in (0, 2, 4):
        v = int(hx[i : i + 2], 16) / 255.0
        lin = v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
        out.append(lin)
    return [out[0], out[1], out[2], 1.0]


def build_mat_dict(name, item, params=None):
    from agent3d.solid import make_resolvers

    num_fn, _ = make_resolvers(params or {})
    cfg = resolve_material(item, num_fn)
    color = cfg.get("color", "#8fa4b8")
    metallic = float(cfg.get("metallic", 0.1))
    roughness = float(cfg.get("roughness", 0.36))
    m = {
        "name": f"m_{name}",
        "pbrMetallicRoughness": {
            "baseColorFactor": srgb_hex_to_linear_rgba(color),
            "metallicFactor": metallic,
            "roughnessFactor": roughness,
        },
    }
    exts = {}
    if "transmission" in cfg and float(cfg["transmission"]) > 0:
        exts["KHR_materials_transmission"] = {"transmissionFactor": float(cfg["transmission"])}
    if "ior" in cfg:
        exts["KHR_materials_ior"] = {"ior": float(cfg["ior"])}
    if "clearcoat" in cfg and float(cfg["clearcoat"]) > 0:
        exts["KHR_materials_clearcoat"] = {
            "clearcoatFactor": cfg["clearcoat"], "clearcoatRoughnessFactor": cfg.get("coat_roughness", .12)
        }
    if cfg.get("aniso"):
        exts["KHR_materials_anisotropy"] = {"anisotropyStrength": cfg["aniso"]}
    if cfg.get("sheen"):
        exts["KHR_materials_sheen"] = {"sheenColorFactor": [cfg["sheen"]] * 3, "sheenRoughnessFactor": .5}
    if cfg.get("iridescence"):
        exts["KHR_materials_iridescence"] = {"iridescenceFactor": cfg["iridescence"]}
    if cfg.get("dispersion"):
        exts["KHR_materials_dispersion"] = {"dispersion": cfg["dispersion"]}
    if cfg.get("subsurface"):
        m["extras"] = {"subsurface": cfg["subsurface"], "subsurfaceRadius": cfg.get("subsurface_radius", .01)}
    if "emissive" in cfg:
        ef = srgb_hex_to_linear_rgba(cfg["emissive"])[:3]
        m["emissiveFactor"] = ef
        if "emission" in cfg:
            exts["KHR_materials_emissive_strength"] = {"emissiveStrength": float(cfg["emission"])}
    if exts:
        m["extensions"] = exts
    return m


def parse_obj(path):
    """Parse .obj stripping mtllib directives; enforces strict bounds and vertex/face limits."""
    verts = []
    vts = []
    faces = []
    face_uvs = {}
    for line_no, line in enumerate(path.read_text(errors="ignore").splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith("#") or re.match(r"^mtllib\b", s, re.IGNORECASE):
            continue
        if s.startswith("v "):
            p = s.split()
            require(len(p) >= 4, f"Malformed OBJ vertex at line {line_no}")
            try:
                vx, vy, vz = float(p[1]), float(p[2]), float(p[3])
            except ValueError as exc:
                raise ValueError(f"Malformed OBJ vertex coordinate at line {line_no}") from exc
            require(len(verts) < MAX_IMPORT_VERTS, f"OBJ exceeds max vertex limit ({MAX_IMPORT_VERTS})")
            verts.append((vx, vy, vz))
        elif s.startswith("vt "):
            p = s.split()
            require(len(p) >= 3, f"Malformed OBJ texcoord at line {line_no}")
            try:
                u, v = float(p[1]), float(p[2])
            except ValueError as exc:
                raise ValueError(f"Malformed OBJ texcoord at line {line_no}") from exc
            vts.append((u, v))
        elif s.startswith("f "):
            toks = s.split()[1:]
            require(len(toks) >= 3, f"Malformed OBJ face at line {line_no}")
            poly = []
            poly_uv = []
            for tok in toks:
                parts = tok.split("/")
                try:
                    raw_vi = int(parts[0])
                except ValueError as exc:
                    raise ValueError(f"Malformed OBJ face index at line {line_no}") from exc
                vi = raw_vi - 1 if raw_vi > 0 else len(verts) + raw_vi
                require(0 <= vi < len(verts), f"OBJ vertex index out of range at line {line_no}")
                poly.append(vi)
                if len(parts) > 1 and parts[1]:
                    try:
                        raw_ti = int(parts[1])
                    except ValueError as exc:
                        raise ValueError(f"Malformed OBJ UV index at line {line_no}") from exc
                    ti = raw_ti - 1 if raw_ti > 0 else len(vts) + raw_ti
                    require(0 <= ti < len(vts), f"OBJ UV index out of range at line {line_no}")
                    poly_uv.append(vts[ti])
                else:
                    poly_uv.append(None)
            for k in range(1, len(poly) - 1):
                require(len(faces) < MAX_IMPORT_FACES, f"OBJ exceeds max face limit ({MAX_IMPORT_FACES})")
                faces.append((poly[0], poly[k], poly[k + 1]))
                for vi, uv in ((poly[0], poly_uv[0]), (poly[k], poly_uv[k]), (poly[k + 1], poly_uv[k + 1])):
                    if uv is not None and vi not in face_uvs:
                        face_uvs[vi] = uv
    uvs = [face_uvs.get(i, (0.0, 0.0)) for i in range(len(verts))] if face_uvs else []
    return verts, faces, uvs


def parse_stl(path):
    """Parse ASCII or binary STL with strict header/buffer length validation."""
    raw = path.read_bytes()
    require(len(raw) > 0, "Empty STL file")
    verts = []
    faces = []

    is_ascii = False
    if raw[:5].lower() == b"solid":
        if len(raw) >= 84:
            n_tri = struct.unpack_from("<I", raw, 80)[0]
            if 84 + n_tri * 50 != len(raw):
                is_ascii = True
        else:
            is_ascii = True

    if is_ascii:
        cur = []
        for line_no, line in enumerate(raw.decode(errors="ignore").splitlines(), start=1):
            s = line.strip()
            if s.startswith("vertex "):
                p = s.split()
                require(len(p) >= 4, f"Malformed STL vertex at line {line_no}")
                try:
                    pt = (float(p[1]), float(p[2]), float(p[3]))
                except ValueError as exc:
                    raise ValueError(f"Malformed STL vertex coordinate at line {line_no}") from exc
                cur.append(pt)
                if len(cur) == 3:
                    require(len(faces) < MAX_IMPORT_FACES, f"STL exceeds max face limit ({MAX_IMPORT_FACES})")
                    off = len(verts)
                    verts.extend(cur)
                    faces.append((off, off + 1, off + 2))
                    cur = []
    else:
        require(len(raw) >= 84, "Truncated binary STL header")
        n_tri = struct.unpack_from("<I", raw, 80)[0]
        require(0 < n_tri <= MAX_IMPORT_FACES, f"Binary STL triangle count out of bounds: {n_tri}")
        require(84 + n_tri * 50 <= len(raw), "Truncated binary STL buffer")
        off_b = 84
        for _ in range(n_tri):
            v0 = struct.unpack_from("<3f", raw, off_b + 12)
            v1 = struct.unpack_from("<3f", raw, off_b + 24)
            v2 = struct.unpack_from("<3f", raw, off_b + 36)
            off = len(verts)
            verts.extend([v0, v1, v2])
            faces.append((off, off + 1, off + 2))
            off_b += 50

    wverts, wfaces = _weld_mesh(verts, faces, tol=1e-6)
    return wverts, wfaces, []


def _iter_mat_texture_refs(mat):
    """Yield every textureInfo dict attached to a glTF 2.0 material."""
    for extension in (mat.get("extensions") or {}).values():
        if isinstance(extension,dict):
            for key,slot in extension.items():
                if key.endswith("Texture") and isinstance(slot,dict) and "index" in slot:
                    yield slot
    pbr = mat.get("pbrMetallicRoughness")
    if isinstance(pbr, dict):
        for slot in ("baseColorTexture", "metallicRoughnessTexture"):
            if isinstance(pbr.get(slot), dict) and "index" in pbr[slot]:
                yield pbr[slot]
    for slot in ("normalTexture", "occlusionTexture", "emissiveTexture"):
        if isinstance(mat.get(slot), dict) and "index" in mat[slot]:
            yield mat[slot]


def _extract_image_bytes(gltf, bin_bytes, img_idx):
    images = gltf.get("images") or []
    require(0 <= img_idx < len(images), f"Invalid glTF image index: {img_idx}")
    img = images[img_idx]
    if "bufferView" in img:
        bvs = gltf.get("bufferViews") or []
        bv_idx = img["bufferView"]
        require(0 <= bv_idx < len(bvs), f"Invalid glTF bufferView index: {bv_idx}")
        bv = bvs[bv_idx]
        off = int(bv.get("byteOffset", 0))
        ln = int(bv.get("byteLength", 0))
        require(0 <= off and ln > 0 and off + ln <= len(bin_bytes), "Image bufferView out of bounds")
        mime = str(img.get("mimeType") or "application/octet-stream")
        return mime, bytes(bin_bytes[off : off + ln])
    uri = img.get("uri")
    if isinstance(uri, str):
        m = _DATA_URI_RE.fullmatch(uri.strip())
        require(m is not None, "External image URIs in GLB are not allowed; embed images or use data URIs")
        mime = m.group(1) or str(img.get("mimeType") or "application/octet-stream")
        raw = base64.b64decode(m.group(2), validate=True)
        require(len(raw) > 0, "Empty data URI image in GLB")
        return mime, raw
    raise ValueError(f"Unsupported glTF image definition at index {img_idx}")


def _extract_pbr_bundle(gltf, bin_bytes, mat_idx):
    """Extract a self-contained PBR material + embedded images/textures/samplers bundle."""
    mats = gltf.get("materials") or []
    if mat_idx is None or not (0 <= mat_idx < len(mats)):
        return None
    src_mat = deepcopy(mats[mat_idx])
    tex_refs = list(_iter_mat_texture_refs(src_mat))
    if not tex_refs:
        return None

    src_textures = gltf.get("textures") or []
    src_samplers = gltf.get("samplers") or []
    tex_map = {}
    img_map = {}
    samp_map = {}
    local_textures = []
    local_images = []
    local_samplers = []
    total_bytes = 0

    for ref in tex_refs:
        old_ti = int(ref["index"])
        if old_ti not in tex_map:
            require(0 <= old_ti < len(src_textures), f"Invalid glTF texture index: {old_ti}")
            src_tex = src_textures[old_ti]
            new_tex = {}
            if "source" in src_tex:
                old_ii = int(src_tex["source"])
                if old_ii not in img_map:
                    mime, raw = _extract_image_bytes(gltf, bin_bytes, old_ii)
                    total_bytes += len(raw)
                    require(
                        total_bytes <= MAX_IMPORT_IMAGE_BYTES,
                        f"GLB embedded textures exceed limit ({MAX_IMPORT_IMAGE_BYTES} bytes)",
                    )
                    img_map[old_ii] = len(local_images)
                    local_images.append({"mimeType": mime, "bytes": raw})
                new_tex["source"] = img_map[old_ii]
            if "sampler" in src_tex:
                old_si = int(src_tex["sampler"])
                require(0 <= old_si < len(src_samplers), f"Invalid glTF sampler index: {old_si}")
                if old_si not in samp_map:
                    samp_map[old_si] = len(local_samplers)
                    local_samplers.append(deepcopy(src_samplers[old_si]))
                new_tex["sampler"] = samp_map[old_si]
            tex_map[old_ti] = len(local_textures)
            local_textures.append(new_tex)
        ref["index"] = tex_map[old_ti]

    return {
        "material": src_mat,
        "textures": local_textures,
        "samplers": local_samplers,
        "images": local_images,
    }


def merge_imported_material(name, imp, pbr_bundle):
    """Build material dict for an imported mesh, preserving embedded PBR texture slots."""
    if not pbr_bundle:
        return build_mat_dict(name, imp)
    mat = deepcopy(pbr_bundle["material"])
    mat["name"] = f"m_{name}"
    if any(k in imp and imp[k] is not None for k in ("material", "color", "metallic")):
        override = build_mat_dict(name, imp)
        pbr_dst = mat.setdefault("pbrMetallicRoughness", {})
        pbr_src = override.get("pbrMetallicRoughness") or {}
        fields = imp.get("material") or {}
        if isinstance(fields, str):
            fields = {"preset": fields}
        for key, factor in (
            ("color", "baseColorFactor"),
            ("metallic", "metallicFactor"),
            ("roughness", "roughnessFactor"),
        ):
            if factor in pbr_src and (key in imp or key in fields or "preset" in fields):
                pbr_dst[factor] = pbr_src[factor]
        if "emissiveFactor" in override:
            mat["emissiveFactor"] = override["emissiveFactor"]
        if "extensions" in override:
            for ext, value in override["extensions"].items():
                if ext == "KHR_materials_ior" and not ("ior" in fields or "preset" in fields):
                    continue
                mat.setdefault("extensions", {})[ext] = value
        if fields.get("transmission") == 0:
            mat.get("extensions", {}).pop("KHR_materials_transmission", None)
    return mat


def parse_glb_merged_with_pbr(path):
    """Merge all mesh nodes from a GLB into Z-up (verts, faces, uvs, pbr_bundle)."""
    gltf, bin_bytes = read_glb(path)
    wms = _world_matrices(gltf)
    verts, faces, uvs = [], [], []
    has_uv = False
    first_mat_idx = None
    meshes = gltf.get("meshes") or []
    for ni, node in enumerate(gltf.get("nodes") or []):
        if "mesh" not in node:
            continue
        if first_mat_idx is None:
            mi = node["mesh"]
            if 0 <= mi < len(meshes):
                for prim in meshes[mi].get("primitives") or []:
                    if "material" in prim:
                        first_mat_idx = prim["material"]
                        break
        info = extract_mesh_zup(gltf, bin_bytes, ni, wms[ni])
        require(len(verts) + len(info["verts"]) <= MAX_IMPORT_VERTS, f"GLB exceeds max vertex limit ({MAX_IMPORT_VERTS})")
        require(len(faces) + len(info["faces"]) <= MAX_IMPORT_FACES, f"GLB exceeds max face limit ({MAX_IMPORT_FACES})")
        off = len(verts)
        verts.extend(info["verts"])
        faces.extend((off + a, off + b, off + c) for a, b, c in info["faces"])
        if info["uvs"]:
            has_uv = True
            uvs.extend(info["uvs"])
        else:
            uvs.extend([(0.0, 0.0)] * len(info["verts"]))
    pbr_bundle = _extract_pbr_bundle(gltf, bin_bytes, first_mat_idx)
    return verts, faces, uvs if has_uv else [], pbr_bundle


def parse_glb_instanced(path):
    """Read a GLB preserving shared meshes, per-node transforms, materials, PBR maps, and extras.

    Returns list of dicts with keys:
      name, prototype, verts, faces, uvs, mat, pbr_bundle, translation, rotation, scale, extras
    """
    from copy import deepcopy
    from .glb_tools import _mat4_mul, gltf_to_zup, quat_gltf_to_zup, read_accessor

    gltf, bin_bytes = read_glb(path)
    meshes = gltf.get("meshes") or []
    materials = gltf.get("materials") or []
    nodes = gltf.get("nodes") or []

    # Decode each unique (mesh_idx, prim_idx) once!
    proto_cache = {}
    for mi, mesh in enumerate(meshes):
        for pi, prim in enumerate(mesh.get("primitives") or []):
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            pos_g = read_accessor(gltf, bin_bytes, attrs["POSITION"])
            verts = [gltf_to_zup(*p) for p in pos_g]
            if "indices" in prim:
                inds = read_accessor(gltf, bin_bytes, prim["indices"])
                faces = [(int(inds[k]), int(inds[k + 1]), int(inds[k + 2])) for k in range(0, len(inds) - 2, 3)]
            else:
                faces = [(k, k + 1, k + 2) for k in range(0, len(verts) - 2, 3)]
            uvs = []
            if "TEXCOORD_0" in attrs:
                uv_raw = read_accessor(gltf, bin_bytes, attrs["TEXCOORD_0"])
                uvs = [(float(u), float(v)) for u, v in uv_raw]
            mat_idx = prim.get("material")
            mat_dict = deepcopy(materials[mat_idx]) if mat_idx is not None and 0 <= mat_idx < len(materials) else {}
            pbr_bundle = _extract_pbr_bundle(gltf, bin_bytes, mat_idx)
            proto_key = mesh.get("name") or f"mesh_{mi}"
            if len(mesh.get("primitives") or []) > 1:
                proto_key = f"{proto_key}_p{pi}"
            proto_cache[(mi, pi)] = {
                "prototype": proto_key,
                "verts": verts,
                "faces": faces,
                "uvs": uvs,
                "mat": mat_dict,
                "pbr_bundle": pbr_bundle,
            }

    out = []
    for ni, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        mi = node["mesh"]
        if not (0 <= mi < len(meshes)):
            continue
        tr_g = node.get("translation", [0.0, 0.0, 0.0])
        tr_z = gltf_to_zup(*tr_g)
        rot_g = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
        rot_z = quat_gltf_to_zup(rot_g)
        sc_g = node.get("scale")
        sc_z = (float(sc_g[0]), float(sc_g[2]), float(sc_g[1])) if sc_g is not None else None
        extras = deepcopy(node.get("extras") or {})
        base_name = node.get("name") or f"node_{ni}"
        prims = meshes[mi].get("primitives") or []
        for pi in range(len(prims)):
            proto = proto_cache.get((mi, pi))
            if proto is None:
                continue
            inst_name = base_name if len(prims) == 1 else f"{base_name}_p{pi}"
            out.append({
                "name": inst_name,
                "prototype": proto["prototype"],
                "verts": proto["verts"],
                "faces": proto["faces"],
                "uvs": proto["uvs"],
                "mat": proto["mat"],
                "pbr_bundle": proto["pbr_bundle"],
                "translation": tr_z,
                "rotation": rot_z,
                "scale": sc_z,
                "extras": extras,
            })
    return out


def parse_glb_merged(path):
    """Merge all mesh nodes from a GLB into a single Z-up (verts, faces, uvs) tuple."""
    verts, faces, uvs, _pbr = parse_glb_merged_with_pbr(path)
    return verts, faces, uvs
