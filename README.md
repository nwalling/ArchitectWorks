# ArchitectWorks

Turns an architect's blueprint set into a Blender model that lands in Unreal Engine at the right size and facing the right way.

It works the way a careful person would: read the drawings into a plain-text description of the building first, argue with that text until it matches the sheets, then build geometry from the text. The sheets are allowed to be vague. The geometry is not.

![The example house, built from the hand-written spec, textured and set in an invented Northern California landscape](docs/images/house.jpg)

*The example house, generated from [`house.yaml`](projects/example-house/house.yaml) and rendered headless in Blender 5.2, from the stone side: six pavilions, a stair tower, the music room, two round cores with their flues, the flat roofs, trellises and glazed links between them. 101 unique meshes, 328 placements.*

## Phase 2 status: reading the sheets

Phase 2 teaches the pipeline to read a sheet instead of being told what is on it. The gate: a draft made from the foundation plan photo, scored against phase 1's hand-written spec as the answer key. Detection proposes, Claude names, and the dimensions written on the drawing win over anything measured in pixels.

| Step | Status |
| --- | --- |
| Detect candidate marks (column marks, center points) | Done: 75 blobs and 327 line convergences. 21 of the 22 hand-placed calibration points are found within 4 px. The miss is the music room center, drawn as an open circle |
| Views for the reader: crops with a sheet-pixel grid and numbered marks | Done |
| The reader: Claude looks at the sheet, zooms with two tools, answers in a fixed JSON schema | Written, and tested against a scripted stand-in. **Not yet run against the API**: it needs `ANTHROPIC_API_KEY` |
| Draft builder: a reading becomes control points and pavilions, every value with its basis | Done |
| Scorer: a draft against the answer key | Done |
| **Gate**: Claude's own reading, drafted and scored | Waiting for an API key |

**The baseline.** Phase 1's hand reading ([`foundation-plan.hand.json`](projects/example-house/readings/foundation-plan.hand.json)), put through the same draft builder, scores **22 of 26 (85%)**. All 9 center points are found, 3 of them exact and 6 within 2". Four of the five pavilions are right in every respect: sides, side length, rotation and which sides are glazed. What it misses, and why:

- **The top dimension chain sits 1¾" from where the key has it.** The column marks say one thing and the living room center says another. The draft goes with the columns and flags it for review; the key went with the center.
- **The living room pavilion is missing.** The hand reading lists no columns for it, so there is nothing to build it from.
- **The stair tower and the two round cores are 2½" to 7" off.** Nothing on the sheet dimensions them, so they are measured through the photo's perspective, and they say so.

That is the bar Claude's reading has to clear, or explain why the key is wrong.

### Running the reader

```bash
pip install -e ".[sheets,reader]"
export ANTHROPIC_API_KEY=...            # or an environment variable on the cloud environment
aw detect projects/example-house/sheets/foundation-plan.jpg
aw read   projects/example-house/sheets/foundation-plan.jpg
aw draft  projects/example-house/readings/foundation-plan.claude.json \
          projects/example-house/sheets/foundation-plan.jpg \
          --score projects/example-house/house.yaml
```

The reader runs `claude-opus-5-5` at effort `high` with adaptive thinking, structured output against [`schema.py`](src/architectworks/reader/schema.py), prompt caching, and the API's server-side refusal fallback. It may take up to 40 turns, each one a few zoomed views of about 1,600 image tokens. A run should cost a dollar or three per sheet; that is an estimate, not a measurement.

Every API response is recorded under `readings/recordings/<sheet>/`, keyed by a hash of the request. Running `aw read` again with the same sheet, marks and prompt replays the recording. `aw read --offline` never calls the API at all. Commit the recordings and a reading can be reproduced by anyone, for free.

| Module | Job |
| --- | --- |
| [`reader/detect.py`](src/architectworks/reader/detect.py) | Candidate marks: `M` blobs (center-surround filter), `C` convergences (many line directions meeting) |
| [`reader/views.py`](src/architectworks/reader/views.py) | What the reader sees: crops with a grid labelled in sheet pixels and the marks circled |
| [`reader/claude.py`](src/architectworks/reader/claude.py) | The reader: prompt, tools, tool loop, recordings |
| [`reader/draft.py`](src/architectworks/reader/draft.py) | Reading to draft: chains give exact values, inked lines link them to features, a projective fit places the rest |
| [`reader/score.py`](src/architectworks/reader/score.py) | Draft against the answer key, after aligning the two origins |

## Phase 1 status: the whole house, checked against the drawings

Phase 1 models the whole house from a hand-written spec. Its gate is that the model's outlines agree with the drawings and the house can be walked in Unreal. The first half needs no Unreal, and is mostly done for the foundation plan:

| Item | Status |
| --- | --- |
| Every pavilion center placed from the dimension chains | Done: 6 of 9 center points are dimensioned, 3 measured |
| All ten dimension chains on the foundation plan close | Done, with two readings settled by the fit (below) |
| Photo of the plan fitted to the model | Done: 22 points, 1.3" mean residual, 2.6" worst |
| Model drawn over the straightened plan and scored | Done: 96% of column outline, 84% of glazing and 68% of wall outline lands on ink (72% before the two new stone walls, below) |
| Flat roofs between the pavilions and over the music room | Done (step 2): outlines from the roof plan, height from the NW elevation |
| Music room skylight, fireplace flues | Done (step 2): the flues check out on both elevations to within 4 px |
| Stone walls that read as stone | Done (step 2): rubble pattern in the previews, two missing stone walls added |
| Outlines checked against the elevations | Done (step 2): both elevations fitted and laid over orthographic renders |
| Interior walls | Not yet: needs the floor plan |
| Walk it in Unreal | Waiting for a machine with Unreal |

<table><tr>
<td><img src="docs/images/foundation-overlay.jpg" alt="The model drawn over the straightened foundation plan"></td>
<td><img src="docs/images/house-top.jpg" alt="Top view of the model"></td>
</tr><tr>
<td><em>The model over the straightened foundation plan: walls red, columns blue, glazing green, center points orange.</em></td>
<td><em>The model from straight above, same orientation.</em></td>
</tr></table>

### How the plan is read

The photo is fitted to the model, not the other way round. [`foundation-plan.calib.yaml`](projects/example-house/sheets/foundation-plan.calib.yaml) lists the pixel positions of 22 named points: center points and columns. Their plan positions come from the spec, so the fit's residuals measure how well spec and drawing agree. The fitted photo is then straightened into plan coordinates, and the model is drawn over it.

That loop settled three readings the photo alone could not:

- **The right chain's "3'-6"" is 3'-5".** That closes its 11'-8" chain, and 3'-5" is half the small hexagon's side.
- **The left chain's "11'-4"" is 11'-8".** The fitted plan measures the round core within ½" of 11'-8"; 11'-4" misses by 3½".
- **The 8'-0" and 11'-8" arc radii are to the face of the 12" block.** The stone facing sits outside the block. The living room and music room arcs are not lettered; they measure 12'-4" and 8'-6".

The glass link between the two north pavilions is lettered 5'-0". The model gets 5'-0" from the pavilion centers and sides alone.

### Step 2: roofs, flues and the elevations

The roof framing plan is fitted to the same plan coordinates from its center points (5" worst residual). The elevations are fitted per view: across from the skylight domes, which stand on the pavilion centers, and up from the lettered level lines. That turns out to be enough to say which way each elevation looks: the southwest one looks along plan −X, the northwest one along plan +Y.

The fireplace flues are the independent check. Nothing about them went into the fits. Their plan positions come from the circles on the roof plan, and both elevations then draw them within 4 px of where the fits put them. Each flue stands 6" to 8" south of the round core it rises from, still inside it.

| What | Where it comes from |
| --- | --- |
| Three flat roofs: the strip between the north pavilions, the north-west hall and stair tower, and one over the music room and the halls round it | Outlines from named points on the roof plan; top at 107'-2" from D-3 (the NW elevation scales 107'-4"). Each is cut back wherever a pavilion roof rises above it, so the two meet along the line where one passes through the other. "ROOFING ON FLAT SURFACES TO BE 4 PLY BUILT-UP ROOF" |
| Glass skylight on the music room roof | Length, rise and ridge-beam overhang from the NW elevation; where it sits north to south is assumed. "ALL SKYLIGHTS TO BE 2 LAYERS OF TEMPERED 1/4" GLASS" |
| Two fireplace flues with ball caps | Plan from the roof plan and both elevations; tops at 115'-3" and 114'-8", 12" pipe, 19" ball |
| Stone walls from the living room to the music room and from the music room to the south-east pavilion | The NW elevation draws stone there without a break |

`aw build --preview` now also renders the model straight on from each fitted elevation's direction, and lays the drawing over it:

![The northwest elevation: drawing, model and both together](docs/images/elevation-northwest.jpg)

[`docs/views`](docs/views) has finished shots from each blueprint view: each elevation drawn above the model in the same view and scale, an eye-level shot from the same side, and the roof framing plan beside the model seen from straight above.

[The southwest elevation](docs/images/elevation-southwest.jpg) compares the same way, and [the glass side](docs/images/house-glass-side.jpg) of the house now shows the flat roofs and flues too.

A second pass, after review against the drawings, added:

| What | Where it comes from |
| --- | --- |
| The skylight is a gable: glass on both slopes, triangular ends 2'-8" across, the ridge beam's tips turned up 7" | NW elevation |
| Redwood trellis outside every glazed side: a pair of 4x4 brackets along the rafter at each column, reaching 3'-4", and 2x2 slats across them | D-1: "2-4x4 TRELLIS SUPPORT BRACKET", "3'-4" TO O.S. OF BRACKET"; the roof plan draws three slats to a side |
| A glass lantern on the living room: posts and fixed glass above the header to a beam at 109'-8", glass facets up to the ring | SW elevation ("FIXED GL.") |
| Steel compression rings standing 5" above the roofing as the skylight curb, clear domes on top | The owner's direction; the elevations draw the band |
| A fascia over the rafter tails, and D-3's trim from the top of masonry up to the roof | D-3: "1"x10" WD. TRIM EA SIDE OF PL." |
| Shingle courses on the conical roofs in the previews | "ROOFING ON 30° SLOPES TO BE COMPOSITION TAB LOCK SHINGLES" |
| Flat roof top 107'-2" and 8" thick | D-3: 5'-8" of masonry, 10" of sill and beam, 8" of roof |
| Glass facets meet the round steel ring along a level line, not in scallops | The elevations draw the ring's lower edge level |
| Continuous blocking from the top of header up to the glass roof | D-1: "CONT. BLK. CUT FROM 2x4" |
| Every glazed bay is a framed sliding pair: two sashes on two tracks with meeting stiles; the glazed links get framed fixed panes | Elevations: "TEMP. GLASS SLIDING DOOR"; D-1: "GLASS SLIDING DOOR FRAME" (frame sizes assumed) |
| One long beam at 109'-8" under the living room's lantern roof, running 6'-2" north of its center | SW elevation |

What the comparison still shows: the model's music room sits about 2'-0" further south than the southwest elevation draws it; the living room's east side is drawn with a glazed gable the model does not have; the living room's cone still stops at the edge of its stone arc, so its underside shows beside the lantern; the slats are lettered "2'-0" O.C." but drawn about 1'-0" apart, and the model follows the drawing; the flat roofs' 1/4" per foot drainage taper is not modelled.

### Textures and the site

The previews can now show the house textured, in a landscape. There is no site plan, so without a map pin the landscape is invented, and the spec's `site` section says so (basis `assumed`). The example now stands on real ground: see [On the real site](#on-the-real-site-and-walking-round-it). What follows describes the invented landscape, which is still what you get with `terrain: {source: invented}`.

- **Textures.** Each material can name a photographic texture set from [Poly Haven](https://polyhaven.com) (CC0), or one made here: river rock (`big_sur_river_rock`, made by `aw assets`, see [below](#what-its-made-of-and-what-grows-round-it)), redwood (`sapele_veneer` for the beams, `japanese_cedar_planks` for the ceilings, both toned to redwood), cream plaster (`white_stucco`), shingles (`roof_slates_02`, darkened toward composition shingles), worn concrete, gravel on the built-up roofs, and withered grass for the ground. The ground gets large, slow patches of light and dark, because a 2 m photo repeated across a hillside averages to one flat colour. Texture coordinates are in metres at true scale. Conical roofs are mapped so shingle courses run level round them, and curved stone wraps round its wall instead of stretching.
- **What comes from the drawings.** Finished grade is 99'-7" (the elevations' FIN. GRADE line, about 5" under the bedroom floor). The ground falls to the north, as their grade lines fall toward the landing and the sunken music room. True north comes from the roof plan's arrow, and it agrees with which way each elevation looks.
- **What is invented.** The landscape is Northern California oak savanna: rolling golden grassland beyond a level pad, hills on the horizon, oaks (broadleaf stand-ins scaled up), firs on the far slopes, shrubs, bunch grass and boulders. The grass is Poly Haven's bunch grass with its own *Dead Amount* control turned most of the way up, because nothing in a Northern California September is green except the trees and the people who forgot to water. The sun is placed for 38.5° N on 20 September at 4:30 pm, over the glazed south-west side.
- **Composition.** Trees, shrubs and rocks keep out of the wedge between each eye-level camera and the house, the way an architectural photographer stands somewhere the oak isn't. The two preview cameras get the same courtesy at render time only: whatever stands in their way is asked to step out of shot while the shutter is open, and back in again afterwards, so it is still there in `generated.blend` and the other views. Grass doesn't, and it thins out toward the edge of its band instead of stopping at a line you could trip over from the air.

```bash
aw assets projects/example-house/house.yaml   # about 750 MB, checked against Poly Haven's md5s, into assets/ (git-ignored)
aw build projects/example-house/house.yaml --preview
```

| From the south-west | From the north-west |
| --- | --- |
| ![South-west](docs/site/site-southwest.jpg) | ![North-west](docs/site/site-northwest.jpg) |

![From the air](docs/site/site-aerial.jpg)

Without the download everything still builds, with flat or procedural materials. The site never goes to Unreal's FBX set: Unreal should build its own landscape and foliage from the same `site` data.

### On the real site, and walking round it

The owner sent a map pin: 36.2364° N, 121.8047° W, a bench on the Big Sur coast 159 m up, forest behind it and Pfeiffer Beach below. With `terrain: {source: usgs}` the site stops being invented, and `aw assets` fetches the real one from [The National Map](https://www.usgs.gov/programs/national-geospatial-program/national-map) (public domain) into `assets/site/`:

- **Ground.** USGS 3DEP elevation at 1 m for 600 m round the pin, and at 15 m out to 6 km. The house sits on a pad graded into it at the survey's median height under the footprint, so cut and fill roughly balance, and the drawings' finished grade still holds at the walls.
- **The sea.** Where the survey says sea level is. The Pacific is a plane at 0 m that carries on to the horizon, which is also how the Pacific does it.
- **Colour, and what grows where.** NAIP aerial photographs: natural colour at 0.5 m, false-colour infrared at 1 m. Near infrared against red (NDVI) sorts every metre into tree canopy, scrub, grass, bare ground and water, and each planting entry grows only on its `cover`: trees where the photograph shows canopy, coastal scrub where it shows scrub, and so on. The photographs were flown in a greener month through a camera with opinions, so they are regraded to September: straw for the grass, grey-green for the sage, the dark of oak and redwood, tan for the roads. The real trails, ridges and shadows stay where they are.
- **The clearing.** The pin lands on an existing house, a pool and two drives, which the aerial photograph would otherwise paint flat round the new house like a very detailed rug. Within `clear` (130 ft) of the building, the photographs and the cover read from them are swapped for a patch of hillside from nearby. The patch is chosen so that the ground round *it* looks like the ground round the house, place for place, and the seam doesn't show. Inside that, `bare` outlines the graded pad itself (see the owner's photograph, below), where nothing grows. No trees within 30 ft of the house, California's defensible-space rule, zone 1, except the stand of conifers that the photograph shows already standing just over the pad's north edge; that conversation is between the trees and the fire marshal.
- **Haze.** Distant ground and sea fade toward the sky photograph's own horizon, in the materials themselves, so the renders and the web explorer fade alike. How fast is set by the sky's `visibility_km` (the distance at which a dark hill fades into the air; 26 km if not given, a clear day on the coast). This site's is 70 km, because in the owner's photograph the ridges 10 km away are dark and only faintly blue, which is how Big Sur looks the morning after a wind has been through.
- **Still stand-ins.** The trees, shrubs and grasses are Poly Haven models, not the real species: broadleaf trees stand in for coast live oak and bay laurel, a fir for the redwoods in the canyon. The succulents and the buckwheat are the real species, modelled here ([below](#what-its-made-of-and-what-grows-round-it)). The sky is a clear one photographed somewhere else entirely, turned so its sun stands where the Big Sur sun does at 11:15 am on 25 August, about when and how the owner's photograph was taken.

```bash
aw assets projects/example-house/house.yaml                 # textures, plants, sky, and the USGS ground
aw build projects/example-house/house.yaml --preview --web  # about 35 minutes of Cycles on 4 CPU cores
```

| From the south-west | Over the roofs to the sea |
| --- | --- |
| ![South-west](docs/site/bigsur-southwest.jpg) | ![To the sea](docs/site/bigsur-ocean.jpg) |

| From the air | From below, to the north-west |
| --- | --- |
| ![From the air](docs/site/bigsur-aerial.jpg) | ![North-west](docs/site/bigsur-northwest.jpg) |

![The house close to, on its graded pad](docs/site/bigsur-house.jpg)

**Walking round it in Blender.** Open `out/house/generated.blend`. It opens looking through the south-west camera, with Cycles set up, so F12 renders what the previews show. The other viewpoints are cameras in the `VIEWS` collection: select one and press Ctrl+Numpad 0 to look through it. To walk, choose View > Navigation > Walk Navigation (Shift+`): the mouse looks, W A S D walk, Q and E go down and up, Tab switches between walking (with gravity) and flying, Shift hurries, and the scroll wheel sets the pace. Click to stay where you are, right-click to go back. Viewport shading set to Rendered shows Cycles live; on a CPU it sharpens over a few seconds each time you stop.

**Walking round it in a browser.** `--web` writes `out/house/web/`: a static page with the house as glTF, the ground, the plants (as models up close and cut-out cards beyond), the sky and a few viewpoints. It needs a web server, not a file:// URL:

```bash
python -m http.server -d projects/example-house/out/house/web 8000   # then open http://localhost:8000
```

Drag to look, W A S D or the arrows to walk, click the ground to go there, or switch to Orbit. Long-press any part of the house to see which sheet it came from. The viewer's source is in `web/src` (three.js); the build bundles it with esbuild, which needs Node and one `npm ci` in `web/`.

Some hosts serve only the file types a web page is expected to have, and look at a `.glb` the way a maître d' looks at flip-flops. `aw web house.yaml --text-copy DIR` writes a copy of the page for them, with every `.glb`, `.bin` and `.hdr` written out as base64 in a `NAME.b64.txt` beside it. The page reads the list from `scene.json` and decodes them as they arrive. The copy is about a fifth larger, so keep the plain one wherever a server will take it.

### The owner's photograph

The owner then sent a photograph of the actual pad, mid-construction: footings, rebar, a sawhorse table doing its best, a low block wall, a wall of tall conifers, golden hills and one large dark mountain, all under a sky with nothing in it. Two red pavilions were drawn on it by hand, with the note that the one on the left is the bedroom. This raised two questions: where was the photographer standing, and which of the four pavilions is "the left one"?

**Where the camera was.** A photograph's skyline is a fingerprint of where it was taken, because mountains are famously reluctant to move. 138 points along this one's ridgeline were traced and fitted against a horizon computed from USGS elevation out to 20 km (`elevation.nationalmap.gov`, at 1 m, 15 m and 40 m). The fit:

| | |
| --- | --- |
| Looking | 355.6° (just west of due north) |
| Tilted | 6.5° up, rolled 2.25° clockwise |
| Angle of view | 42.9° across (about a 46 mm lens on full frame) |
| Misfit | 0.05° rms over the whole skyline |
| Next best heading | 316°, which fits two and a half times worse and looks it |

The skyline fits equally well anywhere within about 50 m of the map pin and falls apart beyond, where the bench's own edge starts hiding the ridges. So the pin is right, and so is the drawings' north arrow.

**Which bedroom.** The skyline says which way the camera looked but not exactly where it stood, so the sketch settles that: the two red pavilions sit at bearings 357° and 10° in the frame, and the only spot on the bench from which two of the plan's pavilions stand at those bearings is about 31 m due south of the house's middle (today, roughly where the pool is). From there the left sketch is the plan's **south pavilion**, 24 m away, and the right one is the south-east pavilion beside it. The pavilions are now named by the compass, since "north-east" turned out to have been a label applied by someone looking at the sheet rather than the sun:

| Sheet position (id) | Was called | Now called |
| --- | --- | --- |
| top right (`pav_tr`) | North-east pavilion | Left bedroom, the south pavilion |
| top left (`pav_tl`) | North-west bedroom pavilion | South-east pavilion |
| middle (`pav_center`) | Center pavilion | Centre pavilion |
| bottom right (`pav_br`) | South-east pavilion | West pavilion |

**What changed to match it.** The `photos` entry in the spec puts a camera where the photograph was taken; it renders through exactly that lens, roll and all, and `aw build` lays the render beside the photograph. The pad is bare graded earth out to the retaining wall (`bare`, in plan coordinates). The conifers are placed by the photograph too: where each tree top stands in it, against the surveyed ground, says how far off and how tall. They come out about 20 m tall: a few big ones close to the north-west corner (the photograph's left), and a dense band on the upper canyon slope, 20 to 40 m north of the house, low enough that the mountain shows over them. Anything further down the slope is hidden by the pad's own edge, which saves the trees a great deal of effort. `bearing` keeps a planting to a compass sector, and `clear_views: false` lets it stand where a site camera would rather it didn't (all but the first 15 m in front of the lens), since the photograph has the last word on where the trees are. The sky is clear, and the sun is a late-summer morning one, high in the south-east.

![The owner's photograph and the model through the same camera](docs/site/owners-photo.compare.jpg)

In Blender the camera is `owners-photo` in the `VIEWS` collection. In the web explorer it is the viewpoint called *As photographed*, where a **Photograph** button lays the photograph over the live view, half see-through and then whole, so you can flick between the pad as it was and the house as drawn. The retaining wall, the footings and the sawhorse are not modelled; the house is drawn finished, since that is rather the point.

### What it's made of, and what grows round it

The owner's direction, once there were renders to argue with: the stone is river rock from Big Sur, the walls inside are a light cream plaster, the beams and wood are redwood, and the plants are Big Sur's own, heavy on succulents.

- **River rock.** No photo library has a wall of rounded Big Sur cobbles in mortar, so `aw assets` makes one (`texture: {generated: big_sur_river_rock}`, in [`texgen.py`](src/architectworks/texgen.py)). It packs cobbles the way a mason does, big ones first and small ones into the gaps, rounds them off and beds them in mortar. Their colours come from what the Big Sur River actually carries down out of the Santa Lucias: speckled granite, banded gneiss, a little marble and sandstone, and the odd rust-stained one that every wall has and nobody chose. The set tiles every 1.6 m, has relief, and lands on disk exactly as a downloaded one would, so nothing downstream can tell it wasn't bought.
- **Cream plaster, redwood ceilings.** A component type can now carry a `lining`: the material of its inside face. The stone walls are river rock outside and cream plaster on the room side: the arcs, the towers, and the walls between pavilions on whichever side faces the middle of the house. The roofs are shingles above and redwood boards below, so ceilings and soffits are boards between the rafters. The hearth stays stone on both sides, as hearths prefer. In Unreal the lining arrives as a second material slot.
- **Redwood.** Straight-grained veneer toned to oiled clear heart. Before, it was grey weathered timber tinted pink and asked to pass.
- **Big Sur natives.** Poly Haven's plants were photographed in South Africa and Europe, so the natives are modelled here (`native:` in a planting entry; [`nativeplants.py`](blendgen/nativeplants.py)) from their field marks. Each is dressed as it would be on the 25th of August:

  | Plant | What it looks like |
  | --- | --- |
  | Bluff lettuce (*Dudleya farinosa*) | Chalky rosettes in clumps, red-tipped in the sun, pale yellow flowers on red stalks, some stalks gone to seed |
  | Sea lettuce (*D. caespitosa*) | Bigger, greener rosettes, many to a clump |
  | Chaparral yucca (*Hesperoyucca whipplei*) | A ball of blue-grey spines. It blooms once, on a stalk taller than you, and then dies, so in August a few stand holding up a dry seed stalk like someone who has made their point |
  | Pacific stonecrop (*Sedum spathulifolium*) | Mats of tiny blue and purple rosettes |
  | Coast buckwheat (*Eriogonum latifolium*) | Grey mounds, their round flower heads gone pink and rust |

  Each is written as a model file shaped like Poly Haven's, with a fine copy for the renders and a coarse one for the browser, so planting and the web explorer treat it like any other.
- **Where they grow.** Round the house they grow in gravel beds (`terrain.beds`): crushed granite out to about 26 ft from the house and through the court, the edge wandering as a raked edge does, kept inside the graded pad. The garden plantings (`garden: true`) grow only there, each kind in its own drifts (`drift`), laid where the other kinds' drifts are not, with gravel between and no plant growing into its neighbour. The yuccas and buckwheat go in first and the rosettes fill round them, which is also how a gardener does it, for the same reason: nobody wants to move a yucca twice. Beyond the beds, the same plants grow where the aerial photographs say they would: yuccas on the chaparral, buckwheat on the open bluff, dudleyas on the rock. Low plants are never moved out of a camera's line of sight: a 3 cm stonecrop has yet to block anybody's view of anything.

| In the garden, on the south side | Inside the south pavilion |
| --- | --- |
| ![Dudleyas, stonecrop and buckwheat in drifts in front of the glazed pavilions](docs/site/bigsur-garden.jpg) | ![Cream plaster on the curved stone wall, redwood rafters and boards overhead, a river-rock pier](docs/site/inside-south-pavilion.jpg) |

The garden view is a site camera like the others (`site-garden`; *In the garden* in the web explorer). The inside view was taken before the rooms had [furniture or lamps](#decorating-the-rooms), and is lit only by the sky through the glass.

### The owner's punch list

Renders invite comments the way wet paint invites a finger, and the fifth round arrived as a list. Here is what came of each item:

| Asked for | What the model does now |
| --- | --- |
| Seal the panels beside the living room's lantern, which read as glass | Vertical redwood boards |
| Clean beam joins, and one beam that ran on far past where it had any business being | Lantern headers and trellis slats meet on mitres, and the long lantern beam stops at its post |
| Round compression rings, in Cor-Ten | Round rings of weathering steel, rusted to a deep brown |
| Shingles brought down flush onto the flat roofs | The cones' shingles run down onto the flat roofs and stop on them, with no gap underneath |
| The flat roofs planted, moss and small succulents | A mat of moss and stonecrop on a thin growing medium (`texture: {generated: big_sur_living_roof}`), with stonecrop and both dudleyas set into it in drifts by the resolver (`living:` on a flat roof). They keep clear of the edges, the flues, the skylight and wherever a cone comes down onto the roof |
| A spinning ventilator on each flue, the pipe in Cor-Ten, and the roof and pipe properly joined | Turbine ventilators on Cor-Ten flues, flashed into the roof. In the web explorer they turn |
| Clean intersections everywhere | A fit pass over the whole structure ([`resolve/clean.py`](src/architectworks/resolve/clean.py)). Where two pieces fill the same space, the one built later is scribed round the other, as a carpenter scribes a board to stone. Two pavilions' roofs and trellises meet on the line midway between them |
| Low redwood decks outside the glazed walls, and a tidier footprint | Decks at floor height, 4 ft out from the glass. Boards run along each wall and meet their neighbours on the mitre like a picture frame, and a rim board runs down into the ground (`deck` elements). The slab is now closed between pavilions only where a flat roof covers it, so the open court is open ground and not a parking lot |
| A cutout under the glass gable | The music room's roof is open under its skylight |
| A denser garden, with gravel between the drifts | Gravel beds round the house and through the court. Each kind of plant grows in its own fuller drifts, set apart from the others, with the gravel showing between (below) |

| The living roof over the south hall | A deck corner, and the garden beyond it |
| --- | --- |
| ![Moss and stonecrop on the flat roof round the glass skylight, Cor-Ten flues with turbine ventilators, shingled cones](docs/site/living-roof.jpg) | ![Redwood deck boards mitred at the corner, a rim board, gravel with drifts of dudleya beyond](docs/site/deck-corner.jpg) |

The sixth round arrived as a screenshot with three numbered complaints about one corner of the south bedroom, followed shortly by a fourth about every round roof in the house. This is how punch lists breed.

| Asked for | What the model does now |
| --- | --- |
| Bring the glass roof's beam down to meet the roof's edge | The glass roof's last hip no longer gives up at the column. It carries on down the cone's cut edge to the eave, where it covers the end of the fascia |
| Thick wooden beams capping the edges of all the round roofs | Every cut edge of every cone gets a redwood barge beam (`barge:` on a conical roof). It runs from the compression ring down to the eave, or onto the flat roof where the cone comes down to one. Its top is flush with the shingles and it is as deep as the roofing and its rafters, so the shingles' raw edge is hidden and the beam lines up with the fascia. Where two pavilions' barges meet, they meet on the midway line, like their roofs |
| A gap between the last column and the stone: glass or a wall? | Glass. The stone arc ends about 2 ft past the bedroom's last column. The foundation plan draws a line from the column to the end of the wall, and the note beside it ends "... WHERE GLASS INTERSECTS MAS. WALL (TYP.)". It is a detail for glass meeting the masonry, held by a bracket. The model puts in a fixed pane on the column's radial line, out to the wall's inside face, with its head under the new barge and a dark bronze bracket where it meets the stone (`glazed_returns:` on a stone arc). The rest of the note describes the wall itself: native rock veneer, 1½" urethane insulation, 8" block with every cell grouted. So the wall is block and stone, and the gap beside it is glass |
| Bring the deck to the edge of the building | The deck's end is now cut on the pavilion's radial line through the column (`radial_ends:` on a deck). It runs past the column, along the end of the stone wall, out to its outer edge. The south-east pavilion's deck got the same treatment |

| The bedroom corner | A living-room roof edge |
| --- | --- |
| ![The south bedroom's last column: the barge carries the glass roof's hip down to the eave, glass fills the slot to the stone wall, and the deck runs out to the wall's end](docs/site/barge-corner.jpg) | ![A redwood barge capping the living room cone's cut edge, over vertical redwood boards and down onto the planted flat roof](docs/site/barge-living.jpg) |

### Decorating the rooms

The seventh round was a photograph of somebody else's dining room, with instructions to do that. The photograph shows a redwood room among redwoods: dark hexagonal tile, a pale wood table, chairs with a hole cut in the back, a white lamp like a stack of saucers, and, past a low redwood wall, a grey sofa, rust leather chairs and a blue rug. All of it is now in the house, which had until then been furnished in the style of a very expensive car park.

The furniture is written in the spec's `interior` section and drawn by [`geom/pieces.py`](src/architectworks/geom/pieces.py). There are 25 forms, from a bed to a grand piano, each built from its own size in feet and inches, so a sofa can be asked to bend to the radius of a stone wall and will do it without complaint.

```yaml
interior:
  finish: {wood: ash, leather: leather_rust, cloth: wool_grey, ...}      # what each part is made of, unless a piece says otherwise
  pieces:
    sofa_arc: {form: sofa, size: [10'-0", 2'-10", 2'-4"], seats: 4, bend: 11'-1"}
  rooms:
    - id: living
      items: [{piece: sofa_arc, turn: 296}, {piece: books_flat, atop: low}, ...]
      lamps: [{lamp: lantern, up: 3'-3", watts: 14}]
```

| Room | What is in it |
| --- | --- |
| Dining, the centre pavilion | Ash table for six, the chairs with the hand-hold, the layered white pendant, oranges, a young fir in a terracotta pot |
| Living room, round the hearth | Grey sofa bent to the stone arc, blue rug cut to match, two rust leather chairs, a paper lantern, and the reference photograph's redwood half-wall and log post along the edge of the drop to the music room |
| Study, the south-east pavilion | A desk facing the ocean, which is no way to get any work done, a curved bookcase, two more leather chairs |
| South bedroom and west bedroom | Beds against the curved plaster, a bench, lamps you can reach |
| Music room | A baby grand, on the grounds that the drawings say music room |

**The resolver checks the furniture as it checks the beams.** Each piece is a solid, tested against the walls, columns, roofs, steps and every other piece in the room, and it has to stand on a floor. `resolve` names anything that doesn't, to a tenth of a litre. This caught a lantern standing in the middle of a flight of steps, where it would have been discovered by someone carrying a tray.

**The rooms had some building work done first.** No sheet shows the floors of the glazed links, so `floors.patches` carries the slab out to the glass that encloses them. The music room's floor is 1'-8" below the rest of the house, as drawn, with no drawn way of getting down to it. There are now three easy rises down from the dining room (`floors.steps`). There were briefly three from the living room as well, until somebody tried to walk down them in the explorer and met the edge of the dining room's roof, which passes 4'-7" above that spot and does not give way. The half-wall now runs across the drop there, and a test measures the headroom over every step. The upper slab's edge is turned down to the lower one, because otherwise the hillside looked in through the gap. Slabs take a `lining` too, which is how the tile gets onto the top of them. The tile is made here like the river rock (`hex_tile_charcoal`). Wood grain now runs along every beam and board instead of wherever it happened to be pointing.

**What is a guess.** All of it. The furniture, the lamps, the tile, the steps and what each room is for are a decorating scheme, and the spec marks every one `assumed`. The floor plan sheet is missing from the set, and it is the one that would show the kitchen, the bathrooms and the tower's stair, so none of those is modelled. A house with a grand piano and no sink is not a design statement. It is a missing sheet.

| Dining | Living room |
| --- | --- |
| ![A pale ash table and six chairs with cut-out backs under a layered white pendant, dark hexagonal tile, redwood beams and glass](docs/site/inside-dining.jpg) | ![A grey sofa curved along a cream plaster wall, rust leather chair, paper lantern, blue rug, redwood rafters](docs/site/inside-living.jpg) |

| Study | South bedroom |
| --- | --- |
| ![Two rust leather chairs and a desk in a glazed pavilion with the ocean beyond](docs/site/inside-study.jpg) | ![A bed with a rust throw against a curved plaster wall, sun through the glass roof](docs/site/inside-bedroom.jpg) |

The spec's `views` become cameras named `inside-*` in the `VIEWS` collection, `--preview` renders them (`preview/inside-*.png`) exposed for the room instead of the hillside, and the web explorer offers the same rooms as viewpoints. There, your eyes take a second to adjust when you walk in, the lamps nearest you are lit, and the furniture is solid.

## Phase 0 status

Phase 0 proves the back half: a hand-written spec, through Blender, into Unreal. The gate is *the pavilion measures right in Unreal, faces the right way and has collision*.

| Gate item | Status |
| --- | --- |
| Spec → exact geometry, with every value traced to a sheet | Done: 15 components, 52 placements |
| Cross-checks from the drawings (dimension chains, typical rules, levels) | Done: 10 pass, 3 real conflicts reported (below) |
| `.blend` with shared meshes, UCX collision, materials, review collections | Done |
| FBX exporters attached to the `.blend`, run headless | Done: File > Export All Collections reproduces every mesh |
| Every FBX re-imported into Blender and compared with the spec | Done: 15/15 match, scale 1, hull counts equal |
| Unreal import and placement script | Written, run here only against a stand-in `unreal` module |
| **Unreal import test** (size, axes, collision, Nanite, every actor's bounds) | **Needs a machine with Unreal 5.8**: see [In Unreal](#in-unreal) |

## Quick start

Python 3.13 on Linux x86-64, Windows or Apple silicon. Those are the platforms with a Blender 5.2 `bpy` wheel.

```bash
python3.13 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,blender,sheets,reader]"   # bpy is ~400 MB; sheets adds OpenCV and SciPy
aw build projects/example-house/house.yaml --preview
pytest -q
```

`pavilion_a.yaml` is the phase 0 spec, a single pavilion. `house.yaml` is the whole house.

Without the `bpy` wheel, point `BLENDER` at a Blender 5.2 LTS binary. The Blender step only needs Blender's own Python:

```bash
BLENDER=/path/to/blender aw build projects/example-house/pavilion_a.yaml
```

Output lands in `projects/example-house/out/<spec name>/`:

| File | What it is |
| --- | --- |
| `resolved.json` | Every mesh and placement in metres, plus checks and derived values |
| `generated.blend` | The model. Rebuilt on every run, so don't edit it; link it from another file |
| `unreal/meshes/*.fbx` | One FBX per unique mesh, `UCX_` collision hulls inside |
| `unreal/manifest.json` | Placements and expected bounds in Unreal space (cm, left-handed) |
| `unreal/import_unreal.py`, `unreal/check_import.py` | Import into the open level, then test it |
| `preview/example-house.glb`, `.png` | Quick look without Blender or Unreal |
| `blender_report.json` | Export mode, file hashes, re-import results, FBX header |
| `sheets/*.overlay.jpg`, `*.check.json` | The model over each calibrated sheet, and the agreement scores |
| `sheets/*.rectified.png` | The sheet straightened into plan coordinates; also a reference plane in the `.blend` |
| `preview/example-house-stone-side.png` | The other side of the house, where the stone walls are |
| `preview/elevation-looking*.png` | Orthographic elevations, one per fitted elevation sheet (with `--preview`) |
| `sheets/*.compare.jpg`, `*.elevation-fit.json` | Each drawn elevation over the matching render, and the fit that lines them up |

## In Unreal

Unreal 5.8 with the Python Editor Script Plugin enabled. Open a level, then in **Output Log > Cmd**:

```
py "C:/path/to/out/pavilion_a/unreal/import_unreal.py"
py "C:/path/to/out/pavilion_a/unreal/check_import.py"
```

Or headless:

```
UnrealEditor-Cmd.exe MyProject.uproject -ExecutePythonScript="C:/path/to/unreal/import_unreal.py" -unattended -nosplash
UnrealEditor-Cmd.exe MyProject.uproject -ExecutePythonScript="C:/path/to/unreal/check_import.py" -unattended -nosplash
```

`check_import.py` logs PASS or FAIL and writes `check_report.json` next to the manifest. The yellow L near the pavilion is the handedness marker. It is 2 m along X, 1 m along Y and 1.5 m tall, so a mirrored, swapped or 100×-scaled import is caught and named, for example: "X and Y are swapped: 'Force Front X Axis' is probably on".

The import script was written against Unreal 5.8 documentation and has not run in a real editor yet. Any engine API that differs is caught and listed in `import_log.json`, not silently skipped. Expect a round of fixes the first time it meets a real editor; that is the point of phase 0.

## How it works

```
sheets ──► Building Spec (YAML) ──► resolve ──► resolved.json ──► blendgen (inside Blender) ──► .blend + FBX
            hand-written in phase 0    plain Python, tested           no geometry decisions           │
                                                                                                      ▼
                                                     manifest.json ──► import_unreal.py ──► check_import.py
```

- **`src/architectworks/spec/`**: the schema. Lengths are written as on the drawings (`7'-7 3/4"`) and parsed to exact fractions, so sums of dimension strings close exactly. Every value carries `src`: sheet, basis and the words on the sheet. Basis ranks dimensioned > rule > measured > assumed.
- **`src/architectworks/resolve/`**: patterns expand into placed components. `radial_pavilion` turns one entry into columns, headers, doors, stone arcs, roof, rafters, ring and skylight. `stone_ring`, `round_mass` and `link` cover towers, cores and the walls between named points. Slabs are one per floor level, unioned from every element's footprint. Every mesh is built and checked (closed, positive volume, planar faces, convex hulls) in plain Python.
- **`src/architectworks/sheets.py`**: fits a photographed sheet to the model, straightens it and scores the model against it.
- **`blendgen/build.py`**: runs inside Blender and imports nothing from this package, so stock Blender runs it. It lays out collections, shares mesh data between placements, attaches FBX exporters, exports, then re-imports every file to check it.
- **`unreal/`**: the import and check scripts, copied into every bundle.
- **`schema/building-spec.schema.json`**: point your editor at it for completion while writing specs (`aw schema` regenerates it).

## What the resolver found in the example

The drawings mostly agree with themselves. Five dimension chains on the foundation plan close exactly, and the hexagon "typ." dimensions follow their geometry to within 1/16". Three things do not agree, and the model says so instead of quietly picking one:

1. **Compression ring radius.** The 30° pitch and the 110'-9" top of ring put the ring at 2'-8 7/8" radius, while the elevation scales to about 2'-3". The geometry uses the derived value.
2. **Conical roof pitch.** The dimensioned top of masonry (105'-8", from D-3) and top of ring give 27.8°, while the general note says 30°. The geometry follows the dimensioned levels.
3. **A 2" step where the glass roof meets the shingle roof** at the end columns follows from 1 and 2. Detail D-2 is cited but missing from the set, and would probably settle all three.

## Findings about the tools

- **Blender 5.2's collection exporter does not create its output folder.** On a failed write it still reports `FINISHED` and logs "Exported". The pipeline creates folders first and checks every file itself.
- **File > Export All Collections skips collections excluded from the view layer.** Component collections are hidden from the viewport instead, which still exports.
- **The FBX files declare 1 unit = 1 m (`UnitScaleFactor` 100) and Y up.** Objects stay at scale 1 through a round trip. Unreal is expected to mirror Y on import; the marker test confirms or refutes that.

## Conventions

| Concern | Rule |
| --- | --- |
| Units | Blender in metres at unit scale 1.0; FBX "FBX Units Scale"; Unreal converts to cm |
| Axes | Blender Z up. Unreal placement: location (100x, −100y, 100z); quaternion (x, y, z, w) → (−x, y, −z, w) |
| Names | `SM_<code>_<Component>_<Variant>`, `M_<Material>`, `UCX_<mesh>_NN` |
| Collision | Convex pieces built with the mesh; curved walls and roofs are split into segments |
| Nanite | On for opaque meshes, off for glass and acrylic |
| Datum | The spec's `datum` level (F.F. 100'-0") is z = 0 |

## Known limits

- The roofs between pavilions, the music room's flat roof, the stair tower roof and the living room roof east of the hearth are not modelled. The floor plan and detail D-2 would settle most of them.
- Interior walls and the remaining connections between pavilions are not read. No kitchen, bathroom or stair is modelled: the floor plan sheet is missing. The slab between pavilions is inferred by closing gaps under 10 feet.
- The small pavilions' ring radius is assumed (1'-6"), so their roof pitches come out steep and are reported as conflicts.
- The two round cores may be fireplace flues that rise above the roof. They are modelled to the top of masonry.
- Not modelled: column notches, gutters and footings.
- The sheets are read by hand with tooling; reading them automatically is phase 2.

The five sheet photos in `projects/example-house/sheets/` are a third party's drawings. Keep this repository private unless you have permission to publish them.
