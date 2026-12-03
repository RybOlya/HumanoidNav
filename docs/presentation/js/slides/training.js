export const html = `
  <div class="kicker">Method · reward and training</div>
  <h2>Reward progress along the walkable route, not the straight line</h2>
  <div class="grid g2">
    <div>
      <div class="card" style="margin-bottom:16px">
        <h3>Route progress</h3>
        <p style="font-size:22px; text-align:center; margin:8px 0">
          r = clip( d<sub>g</sub>(t−1) − d<sub>g</sub>(t), −1, 1 )</p>
        <p>d<sub>g</sub>: walking distance to the goal around this episode's boxes. Walking into a rack earns
          nothing; going around it earns the full reward.</p>
      </div>
      <ul>
        <li>Penalties: collision −20, fall −15, time, jerky commands, closeness to racks, feet and people</li>
        <li>Curricula: obstacle density, docking tolerance, success-guided route sampling</li>
        <li>Domain randomisation: light, colour, camera pose, frame delay, odometry drift</li>
      </ul>
    </div>
    <div style="display:grid; gap:14px">
      <div class="stat"><div class="num">22</div><div class="lbl">training runs in one chain, each changing one or two things</div></div>
      <div class="stat navy"><div class="num">≈ 200 <small>GPU-h</small></div><div class="lbl">total training on one laptop GPU (RTX 5080, 16 GB)</div></div>
      <div class="stat"><div class="num">360</div><div class="lbl">fixed evaluation routes (3 seeds × 120), identical for every policy: paired comparisons with bootstrap CIs</div></div>
    </div>
  </div>
  <aside class="notes">
    The key reward term pays the decrease of the walking distance, recomputed around the boxes of each
    episode. Early on the distance ignored boxes, so walking into a box looked like progress; fixing that was
    one of the first findings. Every policy is evaluated on the same 360 routes, so differences are paired.
  </aside>
`;
