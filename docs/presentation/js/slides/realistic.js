export const html = `
  <div class="kicker">Realistic warehouse, no retraining</div>
  <h2>With boxes parked by the racks and people on their own errands, both walkers reach ≈ 90 %</h2>
  <div class="grid g2" style="align-items:start">
    <div>
      <img src="../assets/img/paths_realistic.png" style="width:100%">
      <p class="lead" style="font-size:0.62em;margin-top:6px">Stress test: 8 boxes in the aisle, people spawned on the route
        heading at the robot. Realistic: 2–4 boxes by the racks, none within 2 m of the goal; social-force people
        start 5–15 m away and yield.</p>
    </div>
    <div>
      <table class="t">
        <tr><th>3 seeds × 120 routes</th><th>Success</th><th>Collision</th><th>Fall</th></tr>
        <tr><td>Isaac Lab walker, stress</td><td class="n">84.4 %</td><td class="n">9.2 %</td><td class="n">3.3 %</td></tr>
        <tr class="hl"><td>Isaac Lab walker, realistic</td><td class="n">92.5 %</td><td class="n">1.7 %</td><td class="n">1.9 %</td></tr>
        <tr><td>SONIC, stress</td><td class="n">76.9 %</td><td class="n">20.8 %</td><td class="n">0</td></tr>
        <tr class="hl"><td>SONIC, realistic</td><td class="n">90.0 %</td><td class="n">9.4 %</td><td class="n">0</td></tr>
      </table>
      <div class="grid g2" style="margin-top:14px; gap:12px">
        <div class="stat"><div class="num">1 <small>of 720</small></div><div class="lbl">collisions with a person that could not be avoided</div></div>
        <div class="stat warn"><div class="num">behaviour</div><div class="lbl">drives into a person who stopped to yield; SONIC clips racks; Isaac Lab misses the last docking turn</div></div>
      </div>
    </div>
  </div>
  <aside class="notes">
    The earlier test sets were deliberately hard. In a realistic layout both final models reach about 90 percent
    without retraining. Replaying every failure showed that almost all goals were reachable without a crash:
    only one of 720 routes had a person blocking the only way. What is left is behaviour, not perception.
  </aside>
`;
