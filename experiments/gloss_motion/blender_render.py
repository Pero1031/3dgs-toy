# -*- coding: utf-8 -*-
"""
Render gloss stimuli with Blender Cycles, matched to the GoLD_rayt scenes of experiments/gloss_percept/make_stimuli.py.
Runs inside Blender (4.5):

    blender -b --factory-startup --python experiments/gloss_motion/blender_render.py -- JOBS.json

JOBS.json (written by make_motion.py):
    {"env": hdr, "env_scale": 2.0, "env_turn_deg": 0, "mesh": ply, "material": {...as in make_stimuli.MATERIALS},
     "device": "OPTIX" | "CUDA" | "CPU", "size": 256, "fov": 30,
     "jobs": [{"c2w": 4x4 camera-to-world in the y-up world of GoLD_rayt (OpenGL convention), "rotate_deg": angle about
               the vertical axis, "spp": 512, "seed": 1, "out": ".../name.pfm",
               "pose_t": time (only with "articulated" in the top level: the model .npz of make_spot.py. The mesh is
               then built from that model instead of "mesh", coloured by its parts, and posed by articulated.py)}, ...]}
    With "articulated", "metal": {"parts": [name endings, e.g. "lleg"], "roughness": 0.3, "colour": [r, g, b]} turns
    those parts of a layered material into bare metal (no coat); the other parts keep their colour under the coat.

Each job writes <out> (linear radiance of the object, premultiplied by its coverage: the environment is not in the
background) and <out without .pfm>_mask.pfm (the coverage, 3 channels), both as PFM.

How the GoLD_rayt scene is matched:
    world       GoLD_rayt is y-up, Blender z-up: (x, y, z) -> (x, -z, y), a rotation of +90 degrees about x. With it the
                equirectangular lookups agree (GoLD_rayt: u = (atan2(z, x) + pi) / 2 pi, v = 1/2 + asin(y) / pi), so the
                environment is not turned
    camera      the same camera-to-world matrix moved by that rotation (both look along -z with y up on screen), the
                same field of view
    object      the mesh moved by that rotation; the turn about GoLD_rayt's y is a turn about Blender's z (right-handed
                in both)
    material    "diffuse": a Diffuse BSDF (Lambert). "layered": a Principled BSDF with the base's dielectric specular
                switched off (Specular IOR Level 0), coat weight 1, the coat's IOR and roughness (alpha = roughness^2 in
                both renderers)
    sampling    a 1-pixel box filter (GoLD_rayt jitters uniformly inside the pixel), no clamping, no glossy filter,
                no adaptive sampling, no denoising, up to 16 bounces
"""

import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import articulated as ar  # noqa: E402

CONV = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))   # GoLD_rayt world -> Blender world


def write_pfm(path, rgb_bottom_up):
    """rgb_bottom_up: (H,W,3) float32, bottom row first (PFM's own order and Blender's)"""
    h, w = rgb_bottom_up.shape[:2]
    with open(path, "wb") as f:
        f.write(f"PF\n{w} {h}\n-1.0\n".encode("ascii"))
        f.write(np.ascontiguousarray(rgb_bottom_up, "<f4").tobytes())


def setup(cfg):
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    if cfg["device"] == "CPU":
        cy.device = "CPU"
    else:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = cfg["device"]
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == cfg["device"]
        cy.device = "GPU"
    cy.use_adaptive_sampling = False
    cy.use_denoising = False
    cy.sample_clamp_direct = 0.0
    cy.sample_clamp_indirect = 0.0
    cy.blur_glossy = cfg.get("filter_glossy", 0.0)      # > 0 widens glossy lobes after a blurry bounce (fewer fireflies)
    cy.max_bounces = cy.diffuse_bounces = cy.glossy_bounces = cy.transmission_bounces = 16
    cy.caustics_reflective = cy.caustics_refractive = True
    cy.pixel_filter_type = "BOX"
    cy.filter_width = 1.0
    sc.render.film_transparent = True
    sc.render.resolution_x = sc.render.resolution_y = cfg["size"]
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0

    # environment
    world = bpy.data.worlds.new("env")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexEnvironment")
    tex.image = bpy.data.images.load(cfg["env"])
    tex.interpolation = "Linear"
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = cfg["env_scale"]
    out = nt.nodes.new("ShaderNodeOutputWorld")
    if cfg.get("env_turn_deg"):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.vector_type = "POINT"
        mp.inputs["Rotation"].default_value = (0.0, 0.0, -math.radians(cfg["env_turn_deg"]))
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # an optional distant lamp: {"elev_deg", "azim_deg" (the direction to the lamp, as make_stimuli.cam_from),
    # "strength" (irradiance on a surface facing it), "angle_deg" (its angular diameter)}
    if cfg.get("sun"):
        from mathutils import Vector
        su = cfg["sun"]
        e, az = math.radians(su["elev_deg"]), math.radians(su["azim_deg"])
        to_lamp = CONV.to_3x3() @ Vector((math.cos(e) * math.sin(az), math.sin(e), math.cos(e) * math.cos(az)))
        ld = bpy.data.lights.new("sun", "SUN")
        ld.energy = su["strength"]
        ld.angle = math.radians(su["angle_deg"])
        lamp = bpy.data.objects.new("sun", ld)
        lamp.rotation_mode = "QUATERNION"
        lamp.rotation_quaternion = to_lamp.to_track_quat("Z", "Y")      # a sun lamp shines along its -z
        sc.collection.objects.link(lamp)

    # mesh
    model = None
    if cfg.get("articulated"):
        model = dict(np.load(cfg["articulated"], allow_pickle=False))
        p0 = ar.rest(model)[0]
        me = bpy.data.meshes.new("robot")
        me.from_pydata(p0.tolist(), [], model["faces"].tolist())      # in GoLD_rayt's frame, like an imported file
        me.update()
        obj = bpy.data.objects.new("robot", me)
        sc.collection.objects.link(obj)
        rgba = np.concatenate([model["colour"], np.ones((len(p0), 1), np.float32)], 1).astype(np.float32)
        metal = np.zeros(len(p0), np.float32)
        if cfg.get("metal"):
            ends = tuple(cfg["metal"]["parts"])
            metal = np.array([str(n).endswith(ends) for n in model["names"]], np.float32)[model["part"]]
            rgba[metal > 0, :3] = cfg["metal"].get("colour", [0.91, 0.92, 0.92])
        me.color_attributes.new("base", "FLOAT_COLOR", "POINT").data.foreach_set("color", rgba.ravel())
        me.attributes.new("metal", "FLOAT", "POINT").data.foreach_set("value", metal)
    else:
        bpy.ops.wm.ply_import(filepath=cfg["mesh"])
        obj = bpy.context.selected_objects[0]
    obj.data.transform(CONV)
    obj.data.shade_smooth()
    obj.rotation_mode = "XYZ"

    # material
    m = cfg["material"]
    mat = bpy.data.materials.new("obj")
    mat.use_nodes = True
    mt = mat.node_tree
    mt.nodes.clear()
    mout = mt.nodes.new("ShaderNodeOutputMaterial")
    if m["type"] == "diffuse":
        b = mt.nodes.new("ShaderNodeBsdfDiffuse")
        b.inputs["Color"].default_value = (*m["albedo"], 1.0)
        b.inputs["Roughness"].default_value = 0.0
    elif m["type"] == "layered":
        b = mt.nodes.new("ShaderNodeBsdfPrincipled")
        # GoLD_rayt sums the walks between coat and base exactly (pbrt-v4's LayeredBxDF), which darkens the base under
        # the coat; Principled only scales the base by the coat's albedo. "blender_base_albedo" replaces the base colour
        # by one calibrated against GoLD_rayt (make_motion.py bcalib)
        b.inputs["Base Color"].default_value = (*m.get("blender_base_albedo", m["base"]["albedo"]), 1.0)
        b.inputs["Metallic"].default_value = 0.0
        b.inputs["Specular IOR Level"].default_value = 0.0
        b.inputs["Coat Weight"].default_value = 1.0
        b.inputs["Coat Roughness"].default_value = m["coat"]["roughness"]
        b.inputs["Coat IOR"].default_value = m["coat"]["ior"]
        b.inputs["Coat Tint"].default_value = (1.0, 1.0, 1.0, 1.0)
    elif m["type"] == "sss":
        # translucent series: the base scatters below the surface (random walk); mfp 0 = the same base, opaque
        b = mt.nodes.new("ShaderNodeBsdfPrincipled")
        b.subsurface_method = "RANDOM_WALK"
        b.inputs["Base Color"].default_value = (*m["albedo"], 1.0)
        b.inputs["Metallic"].default_value = 0.0
        b.inputs["IOR"].default_value = m["ior"]
        b.inputs["Roughness"].default_value = m["roughness"]
        b.inputs["Subsurface Weight"].default_value = 1.0 if m["mfp"] > 0 else 0.0
        b.inputs["Subsurface Radius"].default_value = (1.0, 1.0, 1.0)
        b.inputs["Subsurface Scale"].default_value = m["mfp"]
        b.inputs["Subsurface Anisotropy"].default_value = m["anisotropy"]
    else:
        raise SystemExit(f"material type {m['type']} is not matched in Blender")
    if m.get("texture"):
        assert m["type"] != "sss"
        # a grey pattern fixed to the object: noise in object coordinates (metres), base x [1 - c, 1 + c]
        tx = m["texture"]
        tc = mt.nodes.new("ShaderNodeTexCoord")
        nz = mt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = tx["scale"]
        nz.inputs["Detail"].default_value = tx["detail"]
        nz.inputs["Roughness"].default_value = tx["roughness"]
        mr = mt.nodes.new("ShaderNodeMapRange")
        mr.clamp = True
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = tx["fac_range"]
        mr.inputs["To Min"].default_value = 1.0 - tx["contrast"]
        mr.inputs["To Max"].default_value = 1.0 + tx["contrast"]
        key = "Base Color" if m["type"] == "layered" else "Color"
        grey = b.inputs[key].default_value
        assert grey[0] == grey[1] == grey[2], "the pattern scales a grey base"
        mul = mt.nodes.new("ShaderNodeMath")            # a float into a colour socket becomes grey
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = grey[0]
        mt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        mt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
        mt.links.new(mr.outputs["Result"], mul.inputs[0])
        mt.links.new(mul.outputs["Value"], b.inputs[key])
    if model is not None:                               # the parts' own colours as the base colour
        assert not m.get("texture") and m["type"] != "sss"
        at = mt.nodes.new("ShaderNodeAttribute")
        at.attribute_name = "base"
        mt.links.new(at.outputs["Color"], b.inputs["Base Color" if m["type"] == "layered" else "Color"])
        if cfg.get("metal") and m["type"] == "layered":
            mk = mt.nodes.new("ShaderNodeAttribute")
            mk.attribute_name = "metal"
            inv = mt.nodes.new("ShaderNodeMath")
            inv.operation = "SUBTRACT"
            inv.inputs[0].default_value = 1.0
            mt.links.new(mk.outputs["Fac"], inv.inputs[1])
            mt.links.new(mk.outputs["Fac"], b.inputs["Metallic"])
            mt.links.new(inv.outputs["Value"], b.inputs["Coat Weight"])
            b.inputs["Roughness"].default_value = cfg["metal"]["roughness"]
    mt.links.new(b.outputs[0], mout.inputs["Surface"])
    obj.data.materials.clear()
    obj.data.materials.append(mat)

    # camera
    cam_data = bpy.data.cameras.new("cam")
    cam_data.sensor_fit = "AUTO"
    cam_data.angle = math.radians(cfg["fov"])
    cam_data.clip_start = 0.01
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    return sc, obj, cam, model


def main():
    cfg = json.loads(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8").read())
    sc, obj, cam, model = setup(cfg)
    to_blender = lambda x: np.stack([x[:, 0], -x[:, 2], x[:, 1]], 1).astype(np.float32)      # noqa: E731
    tmp = cfg.get("tmp_exr", cfg["jobs"][0]["out"].replace(".pfm", "_tmp.exr"))
    t_all = time.time()
    for i, job in enumerate(cfg["jobs"]):
        t0 = time.time()
        cam.matrix_world = CONV @ Matrix(job["c2w"])
        obj.rotation_euler = (0.0, 0.0, math.radians(job["rotate_deg"]))
        if model is not None:
            q, n, _ = ar.deform(model, job["pose_t"])
            obj.data.vertices.foreach_set("co", to_blender(q).ravel())
            obj.data.normals_split_custom_set_from_vertices(to_blender(n).tolist())
            obj.data.update()
        sc.cycles.samples = job["spp"]
        sc.cycles.seed = job["seed"]
        sc.render.filepath = tmp
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(tmp, check_existing=False)
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        bpy.data.images.remove(img)
        px = px.reshape(h, w, 4)
        write_pfm(job["out"], px[..., :3])
        write_pfm(job["out"].replace(".pfm", "_mask.pfm"), np.repeat(px[..., 3:4], 3, axis=-1))
        print(f"[blender] {i + 1}/{len(cfg['jobs'])} {job['out']} {time.time() - t0:.2f}s", flush=True)
    print(f"[blender] {len(cfg['jobs'])} renders in {time.time() - t_all:.1f} s", flush=True)


main()
