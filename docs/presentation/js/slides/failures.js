export const html = `
  <div class="kicker">Failure analysis</div>
  <h2>Knees and wrists hit first, and most agent collisions are not the robot's fault</h2>
  <div class="grid g21" style="align-items:center">
    <img src="../assets/img/bodies_fault_en.png" style="width:100%">
    <div style="display:grid; gap:12px">
      <div class="stat warn"><div class="num">&gt; 80 %</div><div class="lbl">of first contacts are knees and wrists, outside the 0.4 m planning disc</div></div>
      <div class="stat navy"><div class="num">41 / 51</div><div class="lbl">collisions with people or the AMR while the robot stood or backed away</div></div>
      <div class="stat"><div class="num">≈ 15 %</div><div class="lbl">of routes end in a collision the robot caused (26 % in total)</div></div>
    </div>
  </div>
  <aside class="notes">
    Logging the contact link and whether the robot was moving towards the obstacle changes the picture.
    The body clips racks with knees and arms because routes are planned for a disc around the torso. And half
    of the scripted agents deliberately ignore the robot, which cannot step backwards fast enough. Only about
    15 percent of routes end in a robot-caused collision. The next slides show what removing these causes gives.
  </aside>
`;
