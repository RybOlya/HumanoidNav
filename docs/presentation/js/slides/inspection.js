export const html = `
  <div class="kicker">Inspection use: slow, at night, operator-set goals</div>
  <h2>Walking slower and in the dark costs almost nothing on a typical warehouse</h2>
  <div class="grid g2" style="align-items:start">
    <div>
      <img src="../assets/img/lowlight_cams.jpg" style="width:100%">
      <p class="lead" style="font-size:0.6em;margin-top:4px">Low light: hall at 5–40 % of daylight, robot lamp (35° cone),
        auto-exposure, gain noise. Robot camera, memory map and hazard head.</p>
      <img src="../assets/img/operator_ui.jpg" style="width:100%;margin-top:8px;max-height:230px;object-fit:contain">
    </div>
    <div>
      <table class="t">
        <tr><th>Isaac Lab walker, 360 routes</th><th>Realistic</th><th>Stress</th></tr>
        <tr><td>Normal</td><td class="n">92.5 %</td><td class="n">84.4 %</td></tr>
        <tr class="hl"><td>Capped at 0.6 m/s</td><td class="n">92.8 %</td><td class="n">81.1 % <small>(80.8 uncapped*)</small></td></tr>
        <tr><td>Low light</td><td class="n">90.8 %</td><td class="n">77.2 %</td></tr>
        <tr><th>SONIC</th><th></th><th></th></tr>
        <tr><td>Normal</td><td class="n">90.0 %</td><td class="n">76.9 %</td></tr>
        <tr class="hl"><td>Low light (trained with dark episodes)</td><td class="n">93.9 %</td><td class="n">75.6 %</td></tr>
      </table>
      <p style="font-size:0.5em;color:#666;margin-top:4px">* earlier series, previous version of the people simulation</p>
      <div class="stat warn" style="margin-top:10px"><div class="num">−7.2 <small>pts</small></div><div class="lbl">dark + cluttered for the model that never saw dark episodes: they belong in training</div></div>
    </div>
  </div>
  <aside class="notes">
    The practical use is inspection: the operator clicks places on the map, the robot walks there and faces the
    rack. Capping speed at 0.6 metres per second does not change success. Low light costs at most two points on
    the realistic layout; only the cluttered layout at night needs dark episodes in training, which SONIC had.
    A fine-tune with penalties near people did not help, so the remaining failures are not a reward problem.
  </aside>
`;
