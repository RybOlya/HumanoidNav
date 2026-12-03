export const html = `
  <div class="kicker">Method · digital twin</div>
  <h2>What the robot sees and what it touches come from one scan</h2>
  <div class="grid g12">
    <div style="display:grid; gap:14px">
      <div class="card"><h3>Gaussian splat → camera image</h3>
        <p>Photo-real rendering of the Linden warehouse, batched for all robots with gsplat.</p></div>
      <div class="card"><h3>Mesh of the same scan → physics</h3>
        <p>Collisions, the walkable map and walking distances agree with what is seen.</p></div>
      <div class="card"><h3>Obstacles that were never scanned</h3>
        <p>Boxes, pallets, two people and an AMR exist in physics <b>and</b> are drawn into the image, so they
          can only be known from the camera.</p></div>
    </div>
    <div>
      <img src="media/final_eval/sonic22/policy_m22_s11_last.png" style="width:100%">
      <div class="caption">Evaluation view: camera, BEV memory and hazard prediction for 4 robots; below, the
        warehouse map with paths, boxes and goals</div>
    </div>
  </div>
  <aside class="notes">
    The reconstruction contains both a splat and a mesh in the same frame. The splat gives the camera image,
    the mesh gives physics. We insert obstacles that were not in the scan: they collide in physics and are
    composited into the image where they are closer than the splat surface. Otherwise the policy could
    memorise the empty warehouse instead of looking.
  </aside>
`;
