# V4 localization rescue — a separate conservative policy

This follows the user's rotate-0000 screenshot and the completed, immutable
v4 pose/boundary controls. It is developed on consumed regression examples,
NOT a fresh holdout. All previous source hashes, maps and scores remain intact.

The candidate is exactly the existing padded oriented-affine/four-view UVDoc
prediction, aligned only to the predicted v2 framed material chart. No Coons
boundary replacement or iterative correction enters this policy.

Keep the EXACT v2 framed field unless ALL fixed source-only conditions hold:

1. Its256x256 material samples contain less than90% predicted paper OR its
   raster footprint covers less than90% of the pinned MBD mask.
2. The existing pose candidate is valid and its source-axis departure>=10°.
3. Candidate predicted-paper sampling fraction>=98% AND mask coverage>=95%.
4. Candidate mask/footprint IoU improves by at least5 percentage points.
5. Candidate mask coverage loses no more than1 percentage point.

Empty masks/invalid candidates/failed gates give an explicitly diagnosed exact
anchor fallback. Guards are unchanged. The live pipeline computes the same mask
once, the unchanged framed anchor, and only if needed the unchanged oriented
candidate. Neither filenames, dataset categories, reference pixels/maps, SIFT
scores nor OCR results are inputs. Quarter-turn registration is predicted-only.

The CPU-only freeze may reuse the previously frozen all65 pose candidate maps
and newly frozen same-model MBD masks, verifying BOTH manifests and original
photo hashes. It must check that the framed anchors in both archives are exact.
Freeze all65 policy outputs and both controls before invoking the unchanged
shared scorer. Retain both upstream freeze hashes, per-case decisions, all five
requested raw-RGB outputs and paper/grid overlays. Audit every decision, every
fallback, and exact original-RGB sampling. Verify live inference separately.

These mask scores measure consistency with a model prediction, not independent
segmentation truth. They cannot certify fine unwarping, correct reading
orientation, physical page aspect, invisible margins or real-world generality.
Keep no-match errors undefined. No new default is justified by this protocol.
