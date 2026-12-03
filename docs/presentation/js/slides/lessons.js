export const html = `
  <div class="kicker">Discussion</div>
  <h2>What made it work, and where it stops</h2>
  <div class="grid g2">
    <div class="card">
      <h3>What made it work</h3>
      <ul>
        <li>A twin of <b>the</b> site: appearance and physics from one scan</li>
        <li>Obstacles that exist in physics <b>and</b> in the image</li>
        <li>A hierarchy: three numbers out, walker swappable by fine-tuning</li>
        <li>Simple, checkable inputs: DINO features and a geometric memory</li>
        <li>Failure traces after every step instead of tuning weights</li>
        <li>Preparing a new scan carefully: splat transform, flat floor, no floor bumps in physics</li>
      </ul>
    </div>
    <div class="card">
      <h3>Limits</h3>
      <ul>
        <li>Simulation only, not yet tested on the real robot</li>
        <li>Trained in one warehouse; transfer shown on one simpler scene, with fine-tuning</li>
        <li>Social-force people, not recorded trajectories; low light and lidar simulated</li>
        <li>Flat-floor memory, 4 m range, odometry drift</li>
        <li>SONIC cannot step back or walk slower than 0.2 m/s; knees still exceed the planning disc</li>
      </ul>
    </div>
  </div>
  <aside class="notes">
    As in Miki's thesis, the main lesson is to give a policy trained in simulation simple, verifiable inputs
    and to find failure causes in traces. The limits follow from the same choices.
  </aside>
`;
