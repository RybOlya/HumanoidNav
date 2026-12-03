export const html = `
  <div class="kicker">Step 3 · people, smooth commands, docking</div>
  <h2>Falls came from bang-bang commands, not from the people themselves</h2>
  <div class="grid g21">
    <div>
      <img src="media/fall_analysis/falls_series.png" style="width:100%">
      <div class="caption">Last 5 s before every fall: the command flips 0 ↔ 1 m/s, tracking error grows, tilt follows</div>
    </div>
    <div style="display:grid; gap:12px">
      <div class="stat warn"><div class="num">6.6 vs 3.8</div><div class="lbl">command change before a fall vs normal walking (1/s²) → hard rate limit</div></div>
      <div class="stat"><div class="num">85.0 %</div><div class="lbl">full model (DINOv3, memory, docking 10 cm / 15°), 360 routes, realistic odometry</div></div>
      <div class="stat navy"><div class="num">+3.6 <small>pts</small></div><div class="lbl">gain of a teacher with perfect perception [−0.3, +7.8]: perception is no longer the bottleneck</div></div>
    </div>
  </div>
  <aside class="notes">
    Tracing every step showed that before a fall the navigator flips the command between its limits from
    one step to the next. The walker was trained on slow command changes and loses balance. A hard rate limit
    removed this cause. A privileged teacher that sees every rack, box and person is only 3.6 points better,
    so what remains is planning around moving agents.
  </aside>
`;
