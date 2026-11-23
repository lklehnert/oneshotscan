# Additional controls: limited chromatic correction

Compare two analytic alternatives that keep the smoothed v4 neutral exposure
estimate and change only the color component. No RGB content generator.

1. Estimate the global median centered log-RGB of the existing paper seeds.
2. For the spatial arm, estimate centered log-RGB with a normalized convolution
   of those same seeds, sigma 5.5% of the short side. Blend it towards the
   global median when support falls below 30%; use no local estimate below 5%.
3. Shrink the estimated log chroma towards zero (apply only 65% of its inverse),
   cap its contribution to ±0.14 log units, and add it to the neutral log gain.
   Keep all gains ≥1; use the same headroom and validity protection as the
   learned arms. No seeds or no neutral correction gives exact identity.

This separates an anchoring assumption (roughly neutral paper) from overall
shading. True colored stock can be misidentified. Compare both arms to the
classical, neutral, gated and learned controls, on the same synthetic and
registered-blank sets. Keep the previously fixed training/selection unchanged.
