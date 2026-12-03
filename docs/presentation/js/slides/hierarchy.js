export const html = `
  <div class="kicker">Method · control hierarchy</div>
  <h2>The navigator chooses a velocity; a pretrained walker moves the legs</h2>
  <img src="../assets/img/arch_en.png" alt="Architecture of the navigation model" style="width:100%;margin:0.2em 0 0.4em">
  <div class="grid g3">
    <div class="card"><h3>Actor inputs: robot-only</h3>
      <p>Camera features, BEV memory, body velocity estimate, gyro, gravity, goal direction and distance,
        last command.</p></div>
    <div class="card"><h3>Critic inputs: simulator-only</h3>
      <p>True walking distance around obstacles and a 108-ray scan. Used in training, discarded afterwards
        (asymmetric actor-critic).</p></div>
    <div class="card"><h3>Output</h3>
      <p>(v<sub>x</sub>, v<sub>y</sub>, ω<sub>z</sub>), never joint torques. The same navigator was moved to a
        different walker by fine-tuning only.</p></div>
  </div>
  <aside class="notes">
    The navigator outputs three numbers every 0.2 seconds. A walker with frozen weights turns them into joint
    targets. Only the navigator learns, so long image-based training never breaks the gait, and the walker
    can be swapped: we started with the Isaac Lab walker and moved to SONIC, which runs on the real G1.
    The critic gets privileged information; the actor only gets what the real robot has.
  </aside>
`;
