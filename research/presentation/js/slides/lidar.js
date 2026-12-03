export const html = `
  <div class="kicker">RGB navigates, lidar keeps it safe</div>
  <h2>The G1's MID-360 as an independent safety layer, without retraining</h2>
  <div class="grid g2" style="align-items:start">
    <div>
      <table class="t">
        <tr><th>3 seeds × 120 routes</th><th>Lidar</th><th>Success</th><th>Collision</th><th>Timeout</th></tr>
        <tr><td>Isaac Lab, realistic</td><td>–</td><td class="n">92.5 %</td><td class="n">1.7 %</td><td class="n">3.9 %</td></tr>
        <tr class="hl"><td></td><td>✓</td><td class="n">93.6 %</td><td class="n">0</td><td class="n">5.0 %</td></tr>
        <tr><td>SONIC, realistic</td><td>–</td><td class="n">90.0 %</td><td class="n">9.4 %</td><td class="n">0.6 %</td></tr>
        <tr class="hl"><td></td><td>✓</td><td class="n">92.2 %</td><td class="n">4.4 %</td><td class="n">3.3 %</td></tr>
        <tr><td>Isaac Lab, stress</td><td>–</td><td class="n">84.4 %</td><td class="n">9.2 %</td><td class="n">3.1 %</td></tr>
        <tr><td></td><td>✓</td><td class="n">79.7 %</td><td class="n">4.4 %</td><td class="n">14.4 %</td></tr>
        <tr><td>SONIC, stress</td><td>–</td><td class="n">76.9 %</td><td class="n">20.8 %</td><td class="n">2.2 %</td></tr>
        <tr><td></td><td>✓</td><td class="n">73.9 %</td><td class="n">14.2 %</td><td class="n">11.9 %</td></tr>
      </table>
      <p class="lead" style="font-size:0.6em;margin-top:8px">MID-360 pattern on the head: 360°, −60…+10°, 24 channels,
        rays against the scan mesh, boxes and people, 2 cm noise. Speed is capped only if the 0.28 m body disc would
        actually hit a point; walking past racks and people is free, turning is never limited.</p>
    </div>
    <div style="display:grid; gap:12px">
      <div class="stat"><div class="num">0 %</div><div class="lbl">collisions with the Isaac Lab walker on the realistic layout, success up 1.1 pts</div></div>
      <div class="stat navy"><div class="num">½</div><div class="lbl">SONIC collisions on the realistic layout; the rest are people seen too late and racks or boxes clipped by knees and wrists</div></div>
      <div class="stat warn"><div class="num">stops</div><div class="lbl">in clutter, collisions turn into waiting in front of people (6.7–6.9 % timeouts): the navigator never saw the layer</div></div>
    </div>
  </div>
  <aside class="notes">
    Would lidar help? Not as a policy input — perception is not the bottleneck — but as an independent safety
    layer, the way warehouse robots are certified. On the realistic layout it removes all collisions of the
    Isaac Lab walker and halves SONIC's without losing success. In clutter it turns part of the collisions into
    stops; fine-tuning the navigator with the layer in the loop is the fix.
  </aside>
`;
