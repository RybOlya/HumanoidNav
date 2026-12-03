export const html = `
  <div class="kicker">Conclusions</div>
  <h2>Answers to the four questions</h2>
  <table class="t" style="margin-top:10px">
    <tr><th>Step</th><th>Test</th><th>Success</th><th>Answer</th></tr>
    <tr><td>1 · Vision</td><td>static scan, 1024 pairs</td><td class="n">95.8 %</td><td>one camera is enough if the reward knows the obstacles</td></tr>
    <tr><td>2 · Memory</td><td>small boxes, 360 routes</td><td class="n">90.3 %</td><td>fewer collisions with unseen boxes (4.4 → 2.8 %)</td></tr>
    <tr><td>3 · People</td><td>boxes, people, AMR, docking, 360 routes</td><td class="n">85.0 %</td><td>after the rate limit, perception is no longer the bottleneck</td></tr>
    <tr><td>4 · Real walker</td><td>SONIC, 360 routes</td><td class="n">71.7 %</td><td>transfers by fine-tuning, 0 falls; limited by body size and agents</td></tr>
    <tr class="hl"><td>Realistic warehouse</td><td>Isaac Lab / SONIC, 360 routes</td><td class="n">92.5 / 90.0 %</td><td>no retraining; slow and dark cost ≤ 2 pts; lidar layer → 0 / 4.4 % collisions</td></tr>
    <tr class="hl"><td>New scene</td><td>tunnel, Isaac Lab / SONIC</td><td class="n">94.7 / 86.9 %</td><td>69 / 68 % zero-shot; 1.7–2.7 h fine-tune on one laptop</td></tr>
  </table>
  <div class="grid g3" style="margin-top:22px">
    <div class="stat"><div class="num">1</div><div class="lbl">RGB camera to navigate; lidar only as an optional safety layer</div></div>
    <div class="stat navy"><div class="num">+37 <small>pts</small></div><div class="lbl">over a shortest-path controller that cannot see people (71.7 vs 34.2 %)</div></div>
    <div class="stat warn"><div class="num">≈ 45k <small>UAH</small></div><div class="lbl">development cost; a new site takes a scan and hours of fine-tuning, not weeks</div></div>
  </div>
  <aside class="notes">
    To summarise: one camera and a twin are enough to navigate, the memory closes the blind zone, smooth
    commands remove falls, and the navigator transfers to the real robot's walker. The remaining failures are
    understood and point to body clearance and realistic pedestrians.
  </aside>
`;
