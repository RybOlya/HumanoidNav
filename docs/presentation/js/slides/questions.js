export const html = `
  <div class="kicker">Research questions</div>
  <h2>Four questions, answered in four steps</h2>
  <p class="lead">Each step removes the main limitation of the previous one, following the structure of
    Miki (ETH Zurich, 2025).</p>
  <div class="steps">
    <div class="s"><div class="k">Step 1 · Vision</div><div class="h">Is one camera enough?</div>
      <p>Can the robot pass racks and new boxes with no map, trained only in a digital twin?</p></div>
    <div class="s"><div class="k">Step 2 · Memory</div><div class="h">What about the blind zone?</div>
      <p>Does an explicit memory reduce failures on boxes the camera no longer sees?</p></div>
    <div class="s"><div class="k">Step 3 · People</div><div class="h">Moving agents and docking?</div>
      <p>Does the model hold up when people and an AMR walk towards it and the goal is a pose?</p></div>
    <div class="s"><div class="k">Step 4 · Real walker</div><div class="h">Does it transfer?</div>
      <p>Can the navigator move to the walker of the real G1, and what limits it then?</p></div>
  </div>
  <div class="takeaway">Contribution: <b>RGB-only</b> humanoid navigation in a <b>Gaussian-splat twin</b> with a
    <b>route reward</b>, <b>inserted obstacles</b> and an <b>explicit blind-zone memory</b>, no prior work combines all of these.</div>
  <aside class="notes">
    The literature review found policies with RGB in splat twins, memories for blind zones and safety filters,
    but never all together on a humanoid. The thesis builds the system in four steps, one per question.
  </aside>
`;
