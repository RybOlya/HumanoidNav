export const html = `
  <div class="kicker">Results · overview</div>
  <h2>How the episodes end, step by step</h2>
  <div class="grid g21" style="align-items:center">
    <img src="../assets/img/progress_en.png" style="width:100%">
    <div>
      <ul>
        <li><b>Step 1:</b> RGB equals a controller that knows the route (96 %), but unseen boxes drop it to 57 %</li>
        <li><b>Step 2:</b> BEV memory: fewer box collisions (4.4 → 2.8 %), success 89 → 90 %</li>
        <li><b>Step 3:</b> people, AMR, docking to 10 cm: 85 %</li>
        <li><b>Step 4:</b> real-robot walker: 11 % zero-shot → 72 % after fine-tuning, 0 falls</li>
        <li><b>Realistic warehouse:</b> 92 % (Isaac Lab) and 90 % (SONIC) without retraining; 94 / 92 % with the lidar safety layer</li>
      </ul>
    </div>
  </div>
  <aside class="notes">
    This is the whole story on one chart. Green is success, red collisions, dark falls, yellow timeouts.
    The last four bars are the final models on the realistic warehouse, without and with the lidar layer.
    Note that the route sets differ between bars; each step is compared on matched routes in the next slides.
  </aside>
`;
