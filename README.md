# Stuffing Dungeon

A dungeon crawler for VR headsets, computers and phones, moved by swinging your arms. You are a stuffed monkey.
An original fan game in the style of Gorilla Tag. It is not affiliated with Another Axiom and uses none of its assets.

Play: https://zimonman123-lab.github.io/stuffing-dungeon/

No build step: serve this folder over https and open `index.html`. Add `?low` or `?high` to the address to choose how much is drawn.

## The game

- `js/main.js` the game loop, the player, menus, headset
- `js/rooms.js` the rooms and the floor generator
- `js/traps.js` every trap and how much it hurts (`DMG`)
- `js/foes.js` bears, moths, mimics, Big Stitch, bot friends
- `js/phys`, `js/player` movement and collision, shared with Gorilla Liminality

## How it looks and sounds

- `js/surface.js` stone, wood, iron and cloth, and everything made of them
- `js/arch.js`, `js/props.js`, `js/geo.js` walls, vaults, furniture and trap parts, built from simple shapes
- `js/bake.js` soft light that bounces between the walls, worked out when a floor is made
- `js/shade.js` the shadow of the nearest flame, `js/fire.js` flames, smoke and embers
- `js/air.js` dust, flying chips, sparks off the saws, water that drips and leaves rings
- `js/doll.js` stuffed animals with fur, seams and buttons, `js/limp.js` floppy bodies, loose limbs and cotton
- `js/see.js` skips rooms that no open door shows, `js/beyond.js` paints a hall behind doors that are too far away to build
- `js/sound.js` plays the sounds and gives each room its own echo

## Where the pictures, models and sounds come from

Everything in `assets` was made for this game with the scripts in `workshop`: sculpted surfaces, sewn toys, simulated fire and dust, cotton and sounds. No photos, recordings or bought models were used. Python 3 with numpy, scipy, numba, Pillow and scikit-image runs them; some also use Blender's `bpy`.

The type is cut down from open fonts, see `css/OFL.txt`. three.js is under the MIT License.
