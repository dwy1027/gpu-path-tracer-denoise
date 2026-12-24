# Scenes

Built-in scenes are generated in C++:

- `cornell` — Cornell box with a ceiling area light, glass sphere, and metal sphere
- `spheres` — ground plane, mixed Disney / GGX / dielectric spheres, sky + sun
- `studio` — backdrop, box, and mixed materials

Triangle meshes used by the unit tests:

- `meshes/cube.obj`
- `meshes/triangle.gltf`

Load extra meshes with:

```bash
./build/pt_cpu --scene studio --obj path/to/mesh.obj --width 256 --height 256 --spp 32 --out output/mesh
./build/pt_cpu --scene studio --gltf path/to/mesh.gltf --width 256 --height 256 --spp 32 --out output/mesh
```

McGuire archive scenes are optional and are not stored in this repository. See `scripts/download_mcguire_scenes.sh`.
