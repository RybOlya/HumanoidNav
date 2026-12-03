export const html = `
  <div class="kicker">Step 1 · vision in the twin</div>
  <h2>The camera matches a route-aware controller, but only obstacles reveal why it matters</h2>
  <div class="grid g2">
    <div>
      <h3>Static scan, 1024 start–goal pairs</h3>
      <table class="t">
        <tr><th>Policy</th><th>Success</th><th>Collision</th><th>Fall</th></tr>
        <tr><td>Shortest-path controller (true pose)</td><td class="n">95.3 %</td><td class="n">2.7 %</td><td class="n">2.0 %</td></tr>
        <tr class="hl"><td>RGB policy</td><td class="n">95.8 %</td><td class="n">2.6 %</td><td class="n">1.6 %</td></tr>
        <tr><td>No camera</td><td class="n">91.5 %</td><td class="n">6.6 %</td><td class="n">3.7 %</td></tr>
      </table>
      <p style="margin-top:16px">Without new obstacles the empty warehouse can be memorised: the blind policy is
        only 4 points behind.</p>
    </div>
    <div>
      <h3>Boxes the policy never saw in training</h3>
      <div class="grid g2" style="gap:14px">
        <div class="stat warn"><div class="num">34 %</div><div class="lbl">collisions with a box on the route</div></div>
        <div class="stat warn"><div class="num">51 %</div><div class="lbl">timeouts when a depth safety filter is added only at test time</div></div>
      </div>
      <p style="margin-top:16px">Fix: boxes in training, and the route distance computed <b>around this episode's
        boxes</b>, so walking into a box no longer looks like progress.</p>
    </div>
  </div>
  <div class="takeaway">Test vision on obstacles that are not in the scan, and <b>do not leave safety to test time</b>.</div>
  <aside class="notes">
    The RGB policy reaches the level of a controller with the true pose. But the blind baseline is close,
    because the warehouse never changes. Unseen boxes cause a third of episodes to collide; a filter added
    only at test time trades collisions for timeouts because the policy never learned to work with it.
  </aside>
`;
