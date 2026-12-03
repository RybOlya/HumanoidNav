export const html = `
  <div class="kicker">What people and the AMR cost</div>
  <h2>Without moving agents the same policy reaches 86 %</h2>
  <div class="grid g21" style="align-items:center">
    <img src="../assets/img/agents_cost_en.png" style="width:100%">
    <div style="display:grid; gap:12px">
      <div class="stat warn"><div class="num">−16 <small>pts</small></div><div class="lbl">success lost to people and the AMR (70.0 vs 85.8 %, run 22, 360 routes)</div></div>
      <div class="stat navy"><div class="num">11.9 %</div><div class="lbl">collisions left with no agents at all: racks and boxes, mostly knees and wrists</div></div>
      <div class="stat"><div class="num">9.7 %</div><div class="lbl">collisions with the speed filter, at the cost of 16.7 % timeouts</div></div>
    </div>
  </div>
  <aside class="notes">
    The same 360 routes with the people and the AMR removed: success rises to 86 percent. What remains are
    static contacts by the limbs, which points to whole-body clearance as the next fix. With softer agents
    the filter halves collisions, but again trades them for timeouts.
  </aside>
`;
