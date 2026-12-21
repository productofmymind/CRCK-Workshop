# Changelog

Rebuilt from the Git commit messages. Versions before 0.17.1 are not in this repository.

## 0.18.0 — 2026-12-21
- **Smaller exports again:** the finished file is packed by a new packer (`deflate.py`) that searches for the smallest stream instead of taking zlib's. Same contents, ordinary deflate. Against the previous export: vehicles 4.2% to 4.8% smaller, clothing 0.9% to 3.5%. It takes about 3 to 20 seconds per file; *Smallest file (slower)* in the export dialog turns it off.
- **CRCK Workshop Export** also writes clothing and other Drawable Dictionaries (`.ydd`): select anything inside one. Only that dictionary is exported. Measured on eight clothing files, 5% to 43% smaller than Sollumz alone; a file that is mostly embedded textures gains least.
- The triangle order is chosen by the size the file will have (8-bit colours and weights, meshes split at 65,535 indices) instead of the size of Sollumz's in-memory arrays.
- **Sollumz 2.9.1:** Check Vehicle, Read Hierarchy and everything that reads the material order work again (`get_model_objs() missing ... 'is_frag'`).
- **Glass Collision for Selected** with *Replace existing* no longer stops with an error when several parts are selected, and the new collision keeps the old one's name.
- The export also repacks the other `.ydr`/`.ydd`/`.ytd` files Sollumz writes in the same export.
- The test suite can be run in parts at the same time (`-- 1/3`).
- Fixed the "CRCK Workshop' own" typo in the README, the LOD method tooltip and two docstrings.
- README now mentions **Glass Collision for Selected**.

## 0.17.8 — 2026-11-16
- Glass collision for any selected part (`vht.window_collision_selected`), with a warning before replacing an existing collision.

## 0.17.7 — 2026-11-12
- **Generate LODs:** geometry no ray can reach from outside (windows solid) gives way first and the lowest level leaves it out (*Detail kept inside*, default 0.1). Triangles are shared across parts by measured distance (*Share triangles across parts*). The simplifier takes a weight per triangle.
- New **Automation** group with Generate LODs and **Window Collisions** (a `CAR_GLASS` collision for every window bone; *Replace existing*, *Max triangles*).
- Grab no longer leaves Pose mode or changes the selection; dropping a part onto itself says so.
- An unknown bone whose children all belong under one missing part is named as that part, with a rename quick fix.
- Quick fixes leave Edit mode before applying (a bone rename was ignored in Edit mode); the rename stops if the bone was not renamed.

## 0.17.6 — 2026-11-12
- One **Move Parts** panel; the Bind Parts, Bone Order and Rename Part panels are removed.
- Sections renamed **Check** and **Issues** (with error and warning counts).

## 0.17.5 — 2026-11-12
- Sidebar: short sub-panels, closed by default, in four groups; explanations behind a **Hints** toggle.
- Grab, Drop and Move Up/Down follow the viewport or Outliner selection. Grab is labelled **Grab Selected Bone**.
- `window_lm` and `window_rm` are glass and get the glass collision quick fix.
- The bind quick fix turns Use Physics on.
- Tests: a scenario for every quick fix; panels drawn with hints on and off.

## 0.17.4 — 2026-11-11
- Empty material slots are reported (`EMPTY_MATERIAL_SLOT`) instead of crashing the check; new `MODEL_NO_MATERIAL` warning.
- Glass collision: mirrored windows are built un-mirrored; multi-bone meshes use only faces weighted to the window's bone.
- Default textures quick fix no longer leaves a shared texture Embedded.
- Merge duplicates refuses when the material to keep no longer exists.

## 0.17.3 — 2026-11-10
- Align Spin Axis to Geometry: rear rotors spin on local X, main rotors on local Z; no guessing when the geometry is not clearly flat.
- New check `HV091_ROTOR_ORIGIN` and Local Axes mode **Origin to Spin Centre**.

## 0.17.2 — 2026-10-28
- LOD generation works on Blender 4.0 (corner-normals check uses the Blender version).

## 0.17.1 — 2026-10-27
- First commit in this repository: hierarchy tree, checks and quick fixes, Auto Arrange, Local Axes, Move Parts, materials tools, Generate LODs, CRCK Workshop Export.
