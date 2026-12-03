export const html = `
  <div class="kicker">Step 4 · transfer to the real robot's walker</div>
  <h2>On SONIC the navigator never falls and reaches the goal on 70–72 % of routes</h2>
  <div class="grid g21">
    <div>
      <img src="../assets/img/sonic_runs_en.png" style="width:100%">
      <div class="caption">360 identical routes per bar; runs 17–22 change rewards, inputs and pedestrians</div>
    </div>
    <div style="display:grid; gap:12px">
      <div class="stat warn"><div class="num">11 % → 72 %</div><div class="lbl">zero-shot vs fine-tuned (runs 14–21)</div></div>
      <div class="stat navy"><div class="num">34 %</div><div class="lbl">shortest-path controller that cannot see people, same routes</div></div>
      <div class="stat"><div class="num">0</div><div class="lbl">falls on SONIC (Isaac Lab walker: 5–7 %)</div></div>
    </div>
  </div>
  <div class="takeaway">A speed filter on the hazard map cuts collisions by 4–8 points, but adds as many <b>timeouts</b>.</div>
  <aside class="notes">
    SONIC is slower and responds differently, so the old navigator fails zero-shot. Fine-tuning brings it to
    about 71 percent with no falls, while a controller without vision gets 34 percent: vision is what avoids
    people. Four further runs all stayed between 68 and 72 percent, which is why the next slide looks at
    failures in detail.
  </aside>
`;
