# CRCK Workshop tutorial

A step-by-step guide to the main tools. You need Blender 4.0+, Sollumz 2.8+ and a GTA V vehicle imported with Sollumz.

Contents: [1. Install](#1-install) · [2. Check the vehicle](#2-check-the-vehicle) · [3. Fix problems](#3-fix-problems) · [4. The part tree](#4-the-part-tree) · [5. Generate LODs](#5-generate-lods) · [6. Materials](#6-materials) · [7. CRCK Workshop Export](#7-crckworkshop-export) · [8. Tips](#8-tips-and-troubleshooting)

## 1. Install

1. Download the latest `CRCK-Workshop-<version>.zip` from the [Releases](../../releases) page.
2. In Blender 4.2 or newer: Edit > Preferences > Get Extensions > the arrow menu at the top right > **Install from Disk**. Pick the zip and enable it.
   In Blender 4.0 or 4.1: Edit > Preferences > Add-ons > **Install...**, pick the same zip, and tick CRCK Workshop.
3. Make sure **Sollumz** is enabled too.
4. Restart Blender.

**Find the tools:** select the vehicle's Fragment (or any object inside it), press **N** in the 3D viewport and open the **CRCK Workshop** tab. Everything is in that one tab.
A Drawable Model that is not in a vehicle yet gets Generate LODs and the material tools too; the checks and the part tree need the vehicle.

## 2. Check the vehicle

Press **Check Vehicle**. The line under the button counts errors and warnings, and the **Issues** list fills in.

Click a problem. The box underneath tells you:

- **What is wrong**, using your own bone and object names.
- **Why it matters.**
- **How to fix it** by hand.
- **Quick fix**, if the row has a wrench icon.

| Level | Meaning |
|---|---|
| Error | The export fails or the vehicle is broken in game |
| Warning | Probably wrong, worth fixing before export |
| Info | Worth knowing, often fine |

## 3. Fix problems

1. Click a problem that has a wrench.
2. Press **Preview This Fix**. The change appears in the preview box at the top of the tab. Nothing has changed yet.
3. Untick anything you do not want, then press **Apply Changes**.
4. Ctrl+Z undoes it.

**Preview All Quick Fixes** previews every quick fix at once. **Select** selects the bone or object a problem is about.

**Example: a wheel with no collision.** The game needs a physics group and a collision on every wheel bone. The quick fix copies another wheel's collision onto the bone, moves it into place and turns on Use Physics. If no wheel has a collision, it builds a disc from the wheel model instead.

## 4. The part tree

Open **Vehicle > Hierarchy** and press **Refresh Hierarchy**. You get one tree: the fragment at the top, then every part nested in bone order.

- A part with geometry shows the LOD slots it has (`L01` means L0 and L1).
- A part with a collision has a `[COL]` row.
- Click a row to select the part and everything under it.
- **L0-L4** show one LOD slot on every part. **COL** shows or hides collisions.
- The eye icons, Isolate, Show and Hide only change what you see in the viewport, not the export.

### Move a part

Blender can't drag list rows, so it is grab and drop, in **Vehicle > Move Parts**:

1. Select the bone in the viewport (or click the part's row) and press **Grab Selected Bone**.
2. Select the part you want to drop it on, the same way.
3. Choose **Into** (becomes its child), **Before** or **After** (becomes its sibling).

**Unlink from Parent** makes a part a top-level bone of its own. Ctrl+Z undoes each move. A part keeps its position, its geometry and its collision when it moves.

### Other part tools

- **Auto Arrange** (top of the tab) previews the moves that put parts where vanilla vehicles have them: bones under their usual parents, models and collisions on the bone they are named after. Review the preview, then Apply Changes.
- **Local Axes** changes a bone's axes without moving anything you can see. **Align Spin Axis to Geometry** fixes a rotor that wobbles; **Origin to Spin Centre** fixes a hub that circles as it spins.
- **Bone order:** Move Up and Move Down (Move Parts) move a bone among its siblings. The bone index follows.

## 5. Generate LODs

Open **Automation > Generate LODs**. The method and detail settings are under **Quality**.

1. **Parts:** every part, or only the selected models.
2. **Start from:** L1 (high) or L0 (`_hi`). The panel shows how many parts have a mesh in each level, and warns when some have no mesh to start from.
3. The sliders are the share of triangles each level keeps. They switch to sensible defaults when you change the start level. Set one to 0 to leave that level empty.
4. Press **Generate LODs**.

What to know:

- It **never changes the start mesh** or anything above it.
- A level that already has a mesh is left alone, unless you tick **Replace existing**.
- What cannot be seen from outside the vehicle (the cabin behind the windows, the engine bay, the inner side of panels) is reduced first, and the lowest level leaves it out, as vanilla vehicles do. **Detail kept inside** (Quality) sets how much it counts; 1 turns this off. A part that is entirely inside has no mesh at the lowest level.
- The sliders set the triangles of the whole vehicle at each level. With **Share triangles across parts** on (Quality), a part that would lose its shape keeps more of them and a flat or simple part gives some up, so single parts do not land exactly on the slider's share.
- Material order, UV maps, colour attributes, bone weights and shading are kept.
- Wheels, glass, lights and mirrors keep extra triangles. Change this with *Protect wheels, glass, lights, mirrors* in the Quality box.
- **Method:** CRCK Workshop uses its own simplifier: seams never open into cracks, no material disappears and the triangles stay even. Blender Decimate is there as an alternative.
- Look over L3 and L4 before shipping: a part with fine detail in a small area can lose it at the lowest levels.
- LOD switch distances are **not** set for you.
- Not tested in game yet. Check the result in game.

## 6. Materials

### Material order

Open **Materials > Material Order**. Press **Sort Like Vanilla**, check the preview, then **Apply Changes**. It orders the shaders the way vanilla vehicles do (paint first, tyres last). This is a pattern seen in 11 vehicles, not a proven game rule. You can also load the current order, move materials by hand, press **Preview Order** and apply.

### Paint layers

A colour variant is a material with another paint layer (Primary, Secondary, Pearlescent, Wheel and so on).

1. Select the faces (Edit mode) or the model (Object mode).
2. Make the body paint material the active slot.
3. Press a layer, for example **Secondary**, under *Paint the selection as*.

The variant is created once and reused. **Add Paint Material** makes a new one from a shader and layer. **Livery** turns the active paint material into a livery material.

### Other material tools

- **Default Textures** gives new materials the texture names vanilla vehicles use. **Fill Empty Textures** does the same for existing ones.
- **Usage and Textures** shows which materials the vehicle uses, by how many models and polygons. Select Users selects them, Replace Everywhere swaps one material for another on every LOD.

## 7. CRCK Workshop Export

**File > Export > CRCK Workshop Export**, or **CRCK Workshop > Export Info > CRCK Workshop Export**. Pick an output folder and, in the panel on the right of the file dialog, the **Output**: **Native (.yft)** writes the game file directly, **XML** writes a text .yft.xml file, **Both** writes both. Native is the default.

It runs Sollumz's own exporter with your Sollumz export settings, with one change: normals, tangents, positions and UVs are rounded to a very fine grid (0.05 degrees for normals, 0.06 mm for positions) and vertices that are then equal are merged. Triangles and vertices are then put in the order the GPU's vertex cache likes best, which also makes the file compress better. The set of triangles stays the same. On one test vehicle the file came out 51% smaller than with Sollumz alone (3.73 MB to 1.83 MB). Colours and bone weights are untouched.

For clothing, select anything inside the Drawable Dictionary and use **File > Export > CRCK Workshop Export**: it writes that dictionary as a `.ydd` (and/or `.ydd.xml`). Normals and tangents are rounded to 1/512 there (about 0.1 degrees); positions and UVs as above, weights and colours untouched. Embedded textures are not changed, and in many clothing files they are most of the size.

**Smallest file (slower)**, in the same panel and on by default, packs the native file harder: up to about 5% smaller with the same contents, for about 3 to 20 seconds more per file. Turn it off for quick test exports.

Otherwise select the vehicle's Fragment first. **Estimate Export Size** (same panel) shows a rough size from a trial export and warns at 256 MiB.

## 8. Tips and troubleshooting

- **The tab isn't there:** Sollumz must be enabled and a vehicle must be selected. Restart Blender after installing or updating.
- **A tool says "incompatible":** your Sollumz version differs from the ones this supports (2.8 and newer; tested with 2.9).
- **Read the preview** before pressing Apply Changes. Ctrl+Z undoes it.
- **Bug or idea:** open an issue on GitHub with a screenshot of the Issues panel.
- **In game:** bone order, physics groups and shader order are tested and work. The other tools have not been tested in game yet, so check their results there.
