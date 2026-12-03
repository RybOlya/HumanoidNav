export const html = `
  <div class="kicker">A scene it has never seen</div>
  <h2>Leake Street tunnel: works zero-shot, near-warehouse level after 2–3 h of fine-tuning</h2>
  <div class="grid g2" style="align-items:start">
    <div>
      <img src="../assets/img/leake_transfer_en.png" style="width:100%">
      <p class="lead" style="font-size:0.55em;margin-top:6px">Same pipeline, same layouts; 70 m graffiti tunnel, no racks,
        uneven floor. Fine-tune: 300 iterations from the final models, 1.7 h (Isaac Lab) / 2.7 h (SONIC) on one laptop.
        Bars: mean over seeds × 120 routes, whiskers = seed range.</p>
    </div>
    <div style="display:grid; gap:12px">
      <img src="../assets/img/leake_isaac_side_030s.jpg" style="width:100%;border-radius:6px">
      <div class="stat"><div class="num">69 → 95 %</div><div class="lbl">Isaac Lab walker, realistic layout; zero-shot failures are mostly timeouts, not collisions</div></div>
      <div class="stat navy"><div class="num">68 → 87 %</div><div class="lbl">SONIC; collisions stay ≈ 10 % (26 % in clutter) — the walker's limit, not the scene's</div></div>
      <div class="stat warn"><div class="num">scan prep</div><div class="lbl">needed: read the splat transform, flatten the floor, drop &lt; 15 cm floor bumps from the collision mesh (falls 22 → 2 %)</div></div>
    </div>
  </div>
  <aside class="notes">
    Is the model tied to the warehouse? We moved both final models to a completely different public scan, a
    graffiti tunnel in London. Without any training they already reach two thirds of the goals, mostly failing by
    running out of time. A few hours of fine-tuning on one laptop bring them to 95 and 85 percent. The tunnel is
    simpler than the warehouse, and whether the fine-tuned model still works in the warehouse is not tested yet.
  </aside>
`;
