export const html = `
  <div class="kicker">The problem</div>
  <h2>Walk to a goal in a busy warehouse, seeing only what the head camera sees</h2>
  <p class="lead">Unitree G1, one forward RGB camera at 1.1 m, goals 2–16 m away along the aisles.
    No map, no lidar, no obstacle positions at deployment.</p>
  <div class="grid g21">
    <div>
      <img src="../assets/img/live_camera.jpg" style="width:100%">
      <div class="caption">What the policy sees: 224 × 126 px head camera, rendered from the digital twin</div>
    </div>
    <div style="display:grid; gap:14px">
      <div class="stat"><div class="num">1.2 <small>m</small></div>
        <div class="lbl">blind zone at the feet: a low box leaves the image before the foot reaches it</div></div>
      <div class="stat warn"><div class="num">3</div>
        <div class="lbl">kinds of obstacles not in the scan: boxes, people, a warehouse robot (AMR)</div></div>
      <div class="stat navy"><div class="num">5 <small>Hz</small></div>
        <div class="lbl">one velocity command every 0.2 s, executed by a pretrained walker</div></div>
    </div>
  </div>
  <aside class="notes">
    The robot gets a goal a few metres to sixteen metres away. Racks block the straight line, boxes appear
    where they were not during the scan, and people walk towards it. The camera looks forward and down, so the
    floor closer than about 1.2 metres is hidden by the body. This blind zone drives one of the main design
    decisions.
  </aside>
`;
