export const html = `
  <div class="kicker">Testing a fix from the failure analysis</div>
  <h2>Tucking the arms looked like +12 points on one seed, but is within noise on 360 routes</h2>
  <div class="grid g2">
    <div>
      <p class="lead" style="margin-bottom:18px">SONIC tracks a whole-body reference from its planner. We overwrite only
        the arm joints of that reference with a tucked pose; legs, torso and balance stay SONIC's own.</p>
      <table class="t">
        <tr><th>Run 22, no retraining</th><th>Seed 11</th><th>360 routes</th><th>Collision</th></tr>
        <tr><td>Planner's arm swing</td><td class="n">69.2 %</td><td class="n">70.0 %</td><td class="n">26.4 %</td></tr>
        <tr class="hl"><td>Arms tucked</td><td class="n">80.8 %</td><td class="n">72.5 %</td><td class="n">25.0 %</td></tr>
      </table>
    </div>
    <div style="display:grid; gap:14px">
      <div class="stat warn"><div class="num">+2.5 <small>pts</small></div><div class="lbl">over 3 seeds; seeds 12 and 13 show no gain</div></div>
      <div class="stat navy"><div class="num">knees</div><div class="lbl">become the main contact; hands still clip racks when turning next to them</div></div>
      <div class="stat"><div class="num">0</div><div class="lbl">falls: the arm pose can be changed safely, so it stays in the next fine-tune (run 23)</div></div>
    </div>
  </div>
  <aside class="notes">
    The failure analysis pointed at the limbs, so we tried the cheapest fix: replace the planner's arm swing
    with a tucked pose. On the first 120 routes success jumped by 12 points; on the other two seeds it did not
    move. Over 360 routes the gain is within noise. Changing the pose alone is not enough: the policy has to
    learn larger clearance, which is what the run 23 fine-tune with wider route margins does.
  </aside>
`;
