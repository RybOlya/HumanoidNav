export const html = `
  <div class="kicker" style="color:#e9c46a">Demo</div>
  <h2>Chained goals in the warehouse, SONIC walker, camera only</h2>
  <video id="demoVideo" src="media/showcase/policy_r22_fair_chase_chase.mp4" muted loop playsinline preload="auto"
    style="width:100%; max-height:540px; object-fit:contain; background:#000"></video>
  <aside class="notes">
    Chase camera behind the robot. The orange line is the planned route to the next goal, shown only for the
    viewer; the policy sees the head camera. Goals are chained without a reset, with new boxes on the way.
  </aside>
`;

let video = null;

export function initialize() {
  video = document.getElementById('demoVideo');
  if (video) video.play().catch(() => {});
}

export function cleanup() {
  if (video) video.pause();
}
