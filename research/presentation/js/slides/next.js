export const html = `
  <div class="kicker">Next steps</div>
  <h2>Where the remaining failures point</h2>
  <div class="grid g3">
    <div class="card"><h3>1 · Whole-body clearance</h3>
      <p>Tucking the arms alone is within noise; fine-tune with tucked arms and wider route margins to
        racks and boxes so the whole body learns clearance (run 23).</p></div>
    <div class="card"><h3>2 · Train with the lidar layer</h3>
      <p>Fine-tune the navigator with the lidar safety layer in the loop, so it plans the detour instead of stopping.</p></div>
    <div class="card"><h3>3 · Real G1 deployment</h3>
      <p>ONNX policy, calibrated camera, SONIC deploy loop; measure success on fixed routes in the real hall.</p></div>
    <div class="card"><h3>4 · Predict people, finish the dock</h3>
      <p>Penalties near people did not help (run 24); predict their motion instead, and add a separate final docking turn.</p></div>
    <div class="card"><h3>5 · Ablations at scale</h3>
      <p>Memory, hazard head and encoder on the 360-route SONIC benchmark.</p></div>
    <div class="card"><h3>6 · Many twins, stairs</h3>
      <p>Train on several scans at once so the model does not forget earlier sites; stairs as a separate walker skill.</p></div>
  </div>
  <aside class="notes">
    The failure analysis gives a clear order: body clearance first, then training with the lidar layer, then the
    real robot. The ablation runs at scale are the main thing missing for a stronger evaluation.
  </aside>
`;
