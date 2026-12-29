# Twelve standalone examples

Open any page locally. Each uses the existing component CSS, script and assets. Every example is synthetic. Use the navigation to change examples or expand “Inspect the input JSON” for the exact view model. The fixture builder lives in [demo.js](../demos/demo.js).

| Component | Test |
| --- | --- |
| [mp-match](../demos/match.html) | Switch score picks and open details |
| [mp-matchday](../demos/matchday.html) | Change between team, score and player panels |
| [mp-players](../demos/players.html) | Step back to a played fixture |
| [mp-trajectory](../demos/trajectory.html) | Select the last five matches |
| [mp-form](../demos/form.html) | Compare the single and three-game forecasts |
| [mp-review](../demos/review.html) | Compare completed and pending checks |
| [mp-discipline](../demos/discipline.html) | Switch to the historical chart |
| [mp-defense](../demos/defense.html) | Select a different ranked player |
| [mp-keeper](../demos/keeper.html) | Compare positive and negative estimates |
| [mp-style](../demos/style.html) | Inspect the previous forecasts |
| [mp-calibration](../demos/calibration.html) | Change the type of review |
| [mp-archive](../demos/archive.html) | Switch forecast horizons |

```html
<link rel="stylesheet" href="./styles/components.css">
<script src="./components/redadv.js"></script>
<script>
  const card = document.createElement("mp-form");
  card.data = {single:{point:54, window:[48,60], confidence:0.45,
    fixtures:[{date:"2030-08-18",opponent:"Northbank"}]}};
  document.body.append(card);
</script>
```
