export const html = `
  <div class="kicker">Step 2 · blind-zone memory</div>
  <h2>A top-down memory keeps the box after it leaves the image, and cuts box collisions</h2>
  <div class="grid g12" style="align-items:center">
    <div>
      <img src="../assets/img/memory_view.png" style="width:100%">
      <div class="caption">Camera and BEV memory: floor colour from past frames; red = true boxes,
        yellow = cells visible now</div>
    </div>
    <div>
      <ul>
        <li>32 × 32 cells of 12.5 cm in front of and around the robot</li>
        <li>Each step: <b>shift</b> by odometry → <b>write</b> visible floor cells (inverse perspective) → <b>fade</b> unseen cells</li>
        <li>A <b>hazard head</b> predicts occupied cells from the memory, trained with simulator ground truth</li>
        <li>Inspectable and usable by a safety filter, unlike a recurrent hidden state</li>
      </ul>
      <div class="grid g2" style="gap:14px; margin-top:14px">
        <div class="stat navy"><div class="num">4.4 → 2.8 %</div><div class="lbl">collisions without / with memory, 360 identical routes</div></div>
        <div class="stat"><div class="num">88.6 → 90.3 %</div><div class="lbl">success: within noise (40 routes had suggested 87.5 → 97.5 %)</div></div>
      </div>
    </div>
  </div>
  <aside class="notes">
    The memory geometry comes from the known camera pose and odometry, not from learning; the policy only
    learns what to do with it. On 40 routes the memory looked like a ten-point gain; repeated on 360 routes
    it lowers collisions with boxes but success changes within noise, and falls stay the same. Lesson: test
    such effects on hundreds of routes. The memory's real value is that it is inspectable and usable by a filter.
  </aside>
`;
