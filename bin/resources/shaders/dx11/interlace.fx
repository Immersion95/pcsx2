// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

Texture2D Texture;
SamplerState Sampler;

cbuffer cb0
{
	float4 ZrH;
};

struct PS_INPUT
{
	float4 p : SV_Position;
	float2 t : TEXCOORD0;
};


// Weave shader
float4 ps_main0(PS_INPUT input) : SV_Target0
{
	const int idx   = int(ZrH.x);     // buffer index passed from CPU
	const int field = idx & 1;        // current field
	const int vpos  = int(input.p.y); // vertical position of destination texture

	if ((vpos & 1) == field)
		return Texture.SampleLevel(Sampler, input.t, 0);
	else
		discard;

	return float4(0.0f, 0.0f, 0.0f, 0.0f);
}


// Bob shader
float4 ps_main1(PS_INPUT input) : SV_Target0
{
	return Texture.SampleLevel(Sampler, input.t, 0);
}


// Blend shader
float4 ps_main2(PS_INPUT input) : SV_Target0
{
	float2 vstep = float2(0.0f, ZrH.y);
	float4 c0 = Texture.SampleLevel(Sampler, input.t - vstep, 0);
	float4 c1 = Texture.SampleLevel(Sampler, input.t, 0);
	float4 c2 = Texture.SampleLevel(Sampler, input.t + vstep, 0);

	return (c0 + c1 * 2 + c2) / 4;
}


// MAD shader - buffering
float4 ps_main3(PS_INPUT input) : SV_Target0
{
	// We take half the lines from the current frame and stores them in the MAD frame buffer.
	// the MAD frame buffer is split in 2 consecutive banks of 2 fields each, the fields in each bank
	// are interleaved (top field at even lines and bottom field at odd lines). 
	// When the source texture has an odd vres, the first line of bank 1 would be an odd index
	// causing the wrong lines to be discarded, so a vertical offset (lofs) is added to the vertical
	// position of the destination texture to force the proper field alignment

	const int    idx    = int(ZrH.x);                                // buffer index passed from CPU
	const int    bank   = idx >> 1;                                  // current bank
	const int    field  = idx & 1;                                   // current field
	const int    vres   = int(ZrH.z) >> 1;                           // vertical resolution of source texture
	const int    lofs   = ((((vres + 1) >> 1) << 1) - vres) & bank;  // line alignment offset for bank 1
	const int    vpos   = int(input.p.y) + lofs;                     // vertical position of destination texture

	// if the index of current destination line belongs to the current fiels we update it, otherwise
	// we leave the old line in the destination buffer
	if ((vpos & 1) == field)
		return Texture.SampleLevel(Sampler, input.t, 0);
	else
		discard;

	return float4(0.0f, 0.0f, 0.0f, 0.0f);
}



// Experimental causal MAD variants. All use the current field and past fields only.
// Thresholds are in normalized RGB units; quality/performance needs proper testing on real games.
float nm_diff(float3 a, float3 b)
{
	float3 d = abs(a - b);
	return max(max(d.x, d.y), d.z);
}

// Confidence-gated edge-directed interpolation. Compare three aligned pairs,
// rather than choosing a diagonal from a single potentially misleading pixel.
float4 nm_edge(float2 p, float2 dy, float dx, float4 hi, float4 lo)
{
	float4 vertical = (hi + lo) * 0.5f;
	if (nm_diff(hi.rgb, lo.rgb) < 0.02f || p.x < 2.5f * dx || p.x > 1.0f - 2.5f * dx)
		return vertical;

	float2 x = float2(dx, 0.0f);
	float4 hm1 = Texture.SampleLevel(Sampler, p - dy - x, 0);
	float4 hp1 = Texture.SampleLevel(Sampler, p - dy + x, 0);
	float4 lm1 = Texture.SampleLevel(Sampler, p + dy - x, 0);
	float4 lp1 = Texture.SampleLevel(Sampler, p + dy + x, 0);
	float4 hm2 = Texture.SampleLevel(Sampler, p - dy - 2.0f * x, 0);
	float4 hp2 = Texture.SampleLevel(Sampler, p - dy + 2.0f * x, 0);
	float4 lm2 = Texture.SampleLevel(Sampler, p + dy - 2.0f * x, 0);
	float4 lp2 = Texture.SampleLevel(Sampler, p + dy + 2.0f * x, 0);

	float cv = (nm_diff(hm1.rgb, lm1.rgb) + 2.0f * nm_diff(hi.rgb, lo.rgb) + nm_diff(hp1.rgb, lp1.rgb)) * 0.25f;
	float ca = (nm_diff(hm2.rgb, lo.rgb) + 2.0f * nm_diff(hm1.rgb, lp1.rgb) + nm_diff(hi.rgb, lp2.rgb)) * 0.25f;
	float cb = (nm_diff(hi.rgb, lm2.rgb) + 2.0f * nm_diff(hp1.rgb, lm1.rgb) + nm_diff(hp2.rgb, lo.rgb)) * 0.25f;
	float best = min(ca, cb);
	if (best + 0.012f >= cv * 0.8f)
		return vertical;

	float4 diagonal = ca < cb ? (hm1 + lp1) * 0.5f : (hp1 + lm1) * 0.5f;
	float confidence = smoothstep(0.012f, 0.07f, cv - best) * smoothstep(0.005f, 0.03f, abs(ca - cb));
	return lerp(vertical, diagonal, confidence);
}

// Select a real source color on high-contrast, locally flat pixel-art edges.
// Continuous-tone areas keep the softer reconstruction: no sharpening halo.
float4 nm_pixel_spatial(float2 p, float2 dy, float dx, float4 hi, float4 lo, float4 previous, float4 soft, bool strict)
{
	// Strict mode never synthesizes an intermediate color, including during warm-up.
	float4 nearest = nm_diff(hi.rgb, soft.rgb) + 0.1f * nm_diff(hi.rgb, previous.rgb) <=
		nm_diff(lo.rgb, soft.rgb) + 0.1f * nm_diff(lo.rgb, previous.rgb) ? hi : lo;
	if (nm_diff(hi.rgb, lo.rgb) < 0.06f || p.x < 2.5f * dx || p.x > 1.0f - 2.5f * dx)
		return strict ? nearest : soft;

	float2 x = float2(dx, 0.0f);
	float4 hm = Texture.SampleLevel(Sampler, p - dy - x, 0);
	float4 hp = Texture.SampleLevel(Sampler, p - dy + x, 0);
	float4 lm = Texture.SampleLevel(Sampler, p + dy - x, 0);
	float4 lp = Texture.SampleLevel(Sampler, p + dy + x, 0);
	// Require actual repeated source colors, not just a smooth gradient.
	float hflat = min(nm_diff(hi.rgb, hm.rgb), nm_diff(hi.rgb, hp.rgb));
	float lflat = min(nm_diff(lo.rgb, lm.rgb), nm_diff(lo.rgb, lp.rgb));
	if (!strict && (hflat > 0.008f || lflat > 0.008f))
		return soft;

	float4 h2m = Texture.SampleLevel(Sampler, p - dy - 2.0f * x, 0);
	float4 h2p = Texture.SampleLevel(Sampler, p - dy + 2.0f * x, 0);
	float4 l2m = Texture.SampleLevel(Sampler, p + dy - 2.0f * x, 0);
	float4 l2p = Texture.SampleLevel(Sampler, p + dy + 2.0f * x, 0);
	float cv = (nm_diff(hm.rgb, lm.rgb) + 2.0f * nm_diff(hi.rgb, lo.rgb) + nm_diff(hp.rgb, lp.rgb)) * 0.25f;
	float ca = (nm_diff(h2m.rgb, lo.rgb) + 2.0f * nm_diff(hm.rgb, lp.rgb) + nm_diff(hi.rgb, l2p.rgb)) * 0.25f;
	float cb = (nm_diff(hi.rgb, l2m.rgb) + 2.0f * nm_diff(hp.rgb, lm.rgb) + nm_diff(h2p.rgb, lo.rgb)) * 0.25f;

	// Match a diagonal only when it is supported by its neighborhood.
	if (ca + 0.015f < min(cb, cv * 0.80f) && nm_diff(hm.rgb, lp.rgb) < 0.025f)
		return hm;
	if (cb + 0.015f < min(ca, cv * 0.80f) && nm_diff(hp.rgb, lm.rgb) < 0.025f)
		return hp;

	// Ambiguous edge: choose one of the known current-field pixels.
	// Previous color breaks ties only; it is never directly blended into the edge.
	float hsupport = nm_diff(hi.rgb, hm.rgb) + nm_diff(hi.rgb, hp.rgb);
	float lsupport = nm_diff(lo.rgb, lm.rgb) + nm_diff(lo.rgb, lp.rgb);
	float hint = (nm_diff(hi.rgb, previous.rgb) - nm_diff(lo.rgb, previous.rgb)) * 0.25f;
	return hsupport + hint <= lsupport ? hi : lo;
}

// Sharp, causal motion compensation. Search up to eight native pixels per
// field horizontally. Integer texel offsets keep the original palette;
// contradictory history matches fall back rather than mixing two images.
float4 nm_compensate(float2 p0, float2 p1, float2 p2, float2 p3, float2 dy, float dx, float native_scale,
	float4 hi, float4 lo, float4 old_hi, float4 old_lo, float4 spatial, float4 fallback)
{
	float stride = max(1.0f, floor(native_scale + 0.5f)) * dx;
	if (p0.x < stride + 0.5f * dx || p0.x > 1.0f - stride - 0.5f * dx)
		return fallback;
	if (max(nm_diff(hi.rgb, old_hi.rgb), nm_diff(lo.rgb, old_lo.rgb)) < 0.035f)
		return fallback;

	float2 side = float2(stride, 0.0f);
	float4 ul = Texture.SampleLevel(Sampler, p0 - dy - side, 0);
	float4 lr = Texture.SampleLevel(Sampler, p0 + dy + side, 0);
	float zero = (nm_diff(hi.rgb, old_hi.rgb) + nm_diff(lo.rgb, old_lo.rgb) +
		nm_diff(ul.rgb, Texture.SampleLevel(Sampler, p2 - dy - side, 0).rgb) +
		nm_diff(lr.rgb, Texture.SampleLevel(Sampler, p2 + dy + side, 0).rgb)) * 0.25f;
	if (zero < 0.035f)
		return fallback;

	// A smooth brightness ramp is not reliable displacement evidence.
	if (max(nm_diff(hi.rgb, ul.rgb), nm_diff(lo.rgb, lr.rgb)) < 0.025f &&
		nm_diff(hi.rgb, lo.rgb) < 0.06f)
		return fallback;

	float best = 2.0f;
	float conflict = 2.0f;
	float4 best_color = fallback;
	bool found = false;
	for (int shift = -8; shift <= 8; shift++)
	{
		if (shift == 0)
			continue;

		float2 d = float2(float(shift) * stride, 0.0f);
		// Check both field history samples and all matching neighborhood taps.
		if (p0.x + 3.0f * d.x < 0.5f * dx || p0.x + 3.0f * d.x > 1.0f - 0.5f * dx ||
			p0.x + 2.0f * d.x < stride + 0.5f * dx || p0.x + 2.0f * d.x > 1.0f - stride - 0.5f * dx)
			continue;
		float2 q = p2 + 2.0f * d;
		float rows = nm_diff(hi.rgb, Texture.SampleLevel(Sampler, q - dy, 0).rgb) + nm_diff(lo.rgb, Texture.SampleLevel(Sampler, q + dy, 0).rgb);
		// Most invalid shifts fail after only two texture reads.
		if (rows > 0.14f)
			continue;
		float cost = (rows + nm_diff(ul.rgb, Texture.SampleLevel(Sampler, q - dy - side, 0).rgb) +
			nm_diff(lr.rgb, Texture.SampleLevel(Sampler, q + dy + side, 0).rgb)) * 0.25f;
		if (cost > 0.06f || zero - cost < 0.025f)
			continue;

		float4 prediction = Texture.SampleLevel(Sampler, p1 + d, 0);
		float4 older = Texture.SampleLevel(Sampler, p3 + 3.0f * d, 0);
		float temporal = nm_diff(prediction.rgb, older.rgb);
		if (temporal > 0.05f)
			continue;
		float score = cost + 0.5f * temporal + 0.0005f * abs(float(shift));
		// Near-perfect matches may restore thin detail absent from BOTH known lines.
		// Less certain matches must also agree broadly with the current field.
		if (score > 0.025f && nm_diff(prediction.rgb, spatial.rgb) > 0.25f)
			continue;

		if (score < best)
		{
			if (found && nm_diff(prediction.rgb, best_color.rgb) > 0.035f)
				conflict = min(conflict, best);
			best = score;
			best_color = prediction;
			found = true;
		}
		else if (nm_diff(prediction.rgb, best_color.rgb) > 0.035f)
			conflict = min(conflict, score);
	}

	// Do not interpolate the winning color with a blurry fallback.
	if (found && best < 0.045f && conflict - best > 0.012f)
		return best_color;
	return fallback;
}

float4 nm_reconstruct(int variant, bool warming_up, int vpos, int field, float2 iptr,
	float2 p0, float2 p1, float2 p2, float2 p3, float2 dy, float sensitivity, float dx, float native_scale)
{
	// Never modify scanlines actually supplied by the current field.
	if ((vpos & 1) == field)
		return Texture.SampleLevel(Sampler, p0, 0);
	// At the outer rows, weave if stable; otherwise use the single valid current-field neighbor.
	// Never sample across the boundary between the two field banks.
	if (iptr.y < dy.y || iptr.y > 0.5f - dy.y)
	{
		float2 offset = iptr.y < dy.y ? dy : -dy;
		float4 neighbor = Texture.SampleLevel(Sampler, p0 + offset, 0);
		if (warming_up)
			return neighbor;

		float4 previous = Texture.SampleLevel(Sampler, p1, 0);
		if (nm_diff(neighbor.rgb, Texture.SampleLevel(Sampler, p2 + offset, 0).rgb) == 0.0f &&
			nm_diff(previous.rgb, Texture.SampleLevel(Sampler, p3, 0).rgb) == 0.0f)
			return previous;
		return neighbor;
	}

	float4 hi = Texture.SampleLevel(Sampler, p0 - dy, 0);
	float4 lo = Texture.SampleLevel(Sampler, p0 + dy, 0);
	if (warming_up)
	{
		float4 edge = nm_edge(p0, dy, dx, hi, lo);
		return variant == 3 ? nm_pixel_spatial(p0, dy, dx, hi, lo, hi, edge, true) : edge;
	}

	float4 center = Texture.SampleLevel(Sampler, p1, 0);
	float4 old_hi = Texture.SampleLevel(Sampler, p2 - dy, 0);
	float4 old_lo = Texture.SampleLevel(Sampler, p2 + dy, 0);
	float4 old_center = Texture.SampleLevel(Sampler, p3, 0);
	float mh = nm_diff(hi.rgb, old_hi.rgb);
	float ml = nm_diff(lo.rgb, old_lo.rgb);
	float mc = nm_diff(center.rgb, old_center.rgb);
	float motion = max(max(mh, ml), mc);
	if (motion == 0.0f)
		return center;

	float vertical_diff = nm_diff(hi.rgb, lo.rgb);

	float4 spatial = nm_edge(p0, dy, dx, hi, lo);
	// Smooth motion confidence with an extra anti-comb test in flat areas.
	float weight = smoothstep(0.015f, sensitivity, motion);
	float comb = (1.0f - smoothstep(0.04f, 0.12f, vertical_diff)) *
		smoothstep(0.02f, 0.09f, nm_diff(center.rgb, spatial.rgb)) *
		smoothstep(0.005f, 0.045f, motion);
	float4 result = lerp(center, spatial, max(weight, comb));

	// Predict the missing sample's color one field ahead by extrapolating
	// the previous opposite-field trend, only where both known rows corroborate it.
	float3 dh = hi.rgb - old_hi.rgb;
	float3 dl = lo.rgb - old_lo.rgb;
	float3 dc = center.rgb - old_center.rgb;
	float3 drift = (dh + dl) * 0.5f;
	float consistency = max(nm_diff(dh, dl), nm_diff(dc, drift));
	float confidence = (1.0f - smoothstep(0.025f, 0.12f, consistency)) *
		smoothstep(0.015f, 0.08f, motion) * (1.0f - smoothstep(0.16f, 0.30f, motion));
	float3 predicted = clamp(center.rgb + 0.5f * dc, float3(0.0f, 0.0f, 0.0f), float3(1.0f, 1.0f, 1.0f));
	float3 guarded = clamp(predicted, max(float3(0.0f, 0.0f, 0.0f), spatial.rgb - 0.12f),
		min(float3(1.0f, 1.0f, 1.0f), spatial.rgb + 0.12f));
	result.rgb = lerp(result.rgb, guarded, confidence * 0.85f);
	// MADI Edge Sharp: strict pixel-art mode, with no interpolated colors.
	// MADI Edge Hybrid: preserve discrete colors on edges while retaining smooth gradients.
	bool strict = variant == 3;
	float4 fallback = nm_pixel_spatial(p0, dy, dx, hi, lo, center, strict ? spatial : result, strict);

	// Coherent brightness changes (fades) are not displacement evidence.
	if (consistency < 0.015f && motion < 0.20f)
		return strict ? fallback : result;

	return nm_compensate(p0, p1, p2, p3, dy, dx, native_scale, hi, lo, old_hi, old_lo, spatial, fallback);
}

// MAD shader - reconstruction
float4 ps_main4(PS_INPUT input) : SV_Target0
{
	// we use the contents of the MAD frame buffer to reconstruct the missing lines from the current
	// field.

	const int code = int(ZrH.x);
	const int idx = code & 3;
	const int variant = (code >> 2) & 7;
	const int    field       = idx & 1;                             // current field
	const int    vpos        = int(input.p.y);                      // vertical position of destination texture
	const float  sensitivity = ZrH.w;                               // passed from CPU, higher values mean more likely to use weave
	const float3 motion_thr  = float3(1.0, 1.0, 1.0) * sensitivity; //
	const float2 bofs        = float2(0.0f, 0.5f);                  // position of the bank 1 relative to source texture size
	const float2 vscale      = float2(1.0f, 0.5f);                  // scaling factor from source to destination texture
	const float2 lofs        = float2(0.0f, ZrH.y) * vscale;        // distance between two adjacent lines relative to source texture size
	const float2 iptr        = input.t * vscale;                    // pointer to the current pixel in the source texture

	float2 p_t0; // pointer to current pixel (missing or not) from most recent frame
	float2 p_t1; // pointer to current pixel (missing or not) from one frame back
	float2 p_t2; // pointer to current pixel (missing or not) from two frames back
	float2 p_t3; // pointer to current pixel (missing or not) from three frames back

	switch (idx)
	{
		case 1:
			p_t0 = iptr;
			p_t1 = iptr;
			p_t2 = iptr + bofs;
			p_t3 = iptr + bofs;
			break;
		case 2:
			p_t0 = iptr + bofs;
			p_t1 = iptr;
			p_t2 = iptr;
			p_t3 = iptr + bofs;
			break;
		case 3:
			p_t0 = iptr + bofs;
			p_t1 = iptr + bofs;
			p_t2 = iptr;
			p_t3 = iptr;
			break;
		default:
			p_t0 = iptr;
			p_t1 = iptr + bofs;
			p_t2 = iptr + bofs;
			p_t3 = iptr;
			break;
	}

	if (variant != 0)
	{
		uint width, height;
		Texture.GetDimensions(width, height);
		return nm_reconstruct(variant, (code & 32) != 0, vpos, field, iptr,
			p_t0, p_t1, p_t2, p_t3, lofs, sensitivity, 1.0f / float(width), ZrH.z);
	}

	// calculating motion, only relevant for missing lines where the "center line" is pointed by p_t1

	float4 hn = Texture.SampleLevel(Sampler, p_t0 - lofs, 0); // new high pixel
	float4 cn = Texture.SampleLevel(Sampler, p_t1, 0);        // new center pixel
	float4 ln = Texture.SampleLevel(Sampler, p_t0 + lofs, 0); // new low pixel

	float4 ho = Texture.SampleLevel(Sampler, p_t2 - lofs, 0); // old high pixel
	float4 co = Texture.SampleLevel(Sampler, p_t3, 0);        // old center pixel
	float4 lo = Texture.SampleLevel(Sampler, p_t2 + lofs, 0); // old low pixel

	float3 mh = hn.rgb - ho.rgb; // high pixel motion
	float3 mc = cn.rgb - co.rgb; // center pixel motion
	float3 ml = ln.rgb - lo.rgb; // low pixel motion

	mh = max(mh, -mh) - motion_thr;
	mc = max(mc, -mc) - motion_thr;
	ml = max(ml, -ml) - motion_thr;

	#if 1 // use this code to evaluate each color motion separately
		float mh_max = max(max(mh.x, mh.y), mh.z);
		float mc_max = max(max(mc.x, mc.y), mc.z);
		float ml_max = max(max(ml.x, ml.y), ml.z);
	#else // use this code to evaluate average color motion
		float mh_max = mh.x + mh.y + mh.z;
		float mc_max = mc.x + mc.y + mc.z;
		float ml_max = ml.x + ml.y + ml.z;
	#endif

	// selecting deinterlacing output

	if ((vpos & 1) == field)
	{
		// output coordinate present on current field
		return Texture.SampleLevel(Sampler, p_t0, 0);
	}
	else if ((iptr.y > 0.5f - lofs.y) || (iptr.y < 0.0 + lofs.y))
	{
		// top and bottom lines are always weaved
		return cn;
	}
	else
	{
		// missing line needs to be reconstructed
		if (((mh_max > 0.0f) || (ml_max > 0.0f)) || (mc_max > 0.0f))
			// high motion -> interpolate pixels above and below
			return (hn + ln) / 2.0f;
		else
		{
			// Check if it's completely static first, we don't need to mess with any of that.
			if((mh_max != -motion_thr.x) || (ml_max != -motion_thr.x) || (mc_max != -motion_thr.x))
			{
				// Check the diff with the above and below lines, if the difference is smaller between the new high and low lines
				// compared to the new centre line and the high line (with some threshold of about 25 color steps), then reconstruct.
				float3 mhln = hn.rgb - ln.rgb;
				float3 mchn = hn.rgb - cn.rgb;
				
				mhln = max(mhln, -mhln) - motion_thr;
				mchn = max(mchn, -mchn) - motion_thr;
				
				float mhln_max = max(max(mhln.x, mhln.y), mhln.z);
				float mchn_max = max(max(mchn.x, mchn.y), mchn.z);

				// The new centre line is a fair chunk different from those surrounding it, so quite likely incorrect.
				if (mhln_max < 0.0f && mchn_max >= (mhln_max * 0.90f))
					return (hn + ln) / 2.0f;
				else
					// low motion -> weave
					return cn;
			}
			else
				// low motion -> weave
				return cn;
		}
	}

	return float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// V4-only causal modes. Wide tests nine spatial directions using aligned
// three-pair support. Symmetric additionally checks a balanced six-tap
// motion neighborhood across both historical field parities. No future field.
float4 nm4_wide_spatial(float2 p, float2 dy, float dx, float4 hi, float4 lo)
{
	float4 vertical = (hi + lo) * 0.5f;
	if (nm_diff(hi.rgb, lo.rgb) < 0.025f || p.x < 1.5f * dx || p.x > 1.0f - 1.5f * dx)
		return vertical;

	float2 x = float2(dx, 0.0f);
	float4 hl = Texture.SampleLevel(Sampler, p - dy - x, 0);
	float4 hr = Texture.SampleLevel(Sampler, p - dy + x, 0);
	float4 ll = Texture.SampleLevel(Sampler, p + dy - x, 0);
	float4 lr = Texture.SampleLevel(Sampler, p + dy + x, 0);
	float base = (nm_diff(hl.rgb, ll.rgb) + 2.0f * nm_diff(hi.rgb, lo.rgb) + nm_diff(hr.rgb, lr.rgb)) * 0.25f;
	if (base < 0.035f)
		return vertical;

	float best = base;
	float second = 2.0f;
	float4 best_color = vertical;
	float4 second_color = vertical;
	bool found = false;
	// Use texel steps here: dy is one output scanline even when the GS is upscaled.
	// A wide angle search should not automatically widen at higher render scale.
	for (int shift = -4; shift <= 4; shift++)
	{
		if (shift == 0)
			continue;
		float margin = (abs(float(shift)) + 1.5f) * dx;
		if (p.x < margin || p.x > 1.0f - margin)
			continue;
		float2 d = float(shift) * x;
		float4 a = Texture.SampleLevel(Sampler, p - dy - d, 0);
		float4 b = Texture.SampleLevel(Sampler, p + dy + d, 0);
		float center_cost = nm_diff(a.rgb, b.rgb);
		float penalty = 0.0025f * abs(float(shift));
		// Two taps reject weak candidates; the more expensive support test is conditional.
		if (center_cost > min(0.16f, base + 0.025f) || center_cost * 0.5f + penalty >= base)
			continue;
		float side_l = nm_diff(Texture.SampleLevel(Sampler, p - dy - d - x, 0).rgb, Texture.SampleLevel(Sampler, p + dy + d - x, 0).rgb);
		float side_r = nm_diff(Texture.SampleLevel(Sampler, p - dy - d + x, 0).rgb, Texture.SampleLevel(Sampler, p + dy + d + x, 0).rgb);
		float score = (2.0f * center_cost + side_l + side_r) * 0.25f + penalty;
		if (score >= base)
			continue;
		float4 color = (a + b) * 0.5f;
		if (score < best)
		{
			if (found)
			{
				second = best;
				second_color = best_color;
			}
			best = score;
			best_color = color;
			found = true;
		}
		else if (score < second)
		{
			second = score;
			second_color = color;
		}
	}

	// Do not invent a diagonal when the vertical estimate is competitive.
	if (!found || best + 0.012f >= base * 0.86f)
		return vertical;
	float confidence = smoothstep(0.012f, 0.075f, base - best);
	if (nm_diff(best_color.rgb, second_color.rgb) > 0.045f)
		confidence *= smoothstep(0.005f, 0.027f, second - best);
	return lerp(vertical, best_color, confidence);
}

// Validate a displacement with both sides of both known rows, then demand
// compatible predictions from the two older opposite-parity fields. The
// prediction is a sampled color, not an extrapolation into an invented palette.
float4 nm4_symmetric_predict(float2 p0, float2 p1, float2 p2, float2 p3, float2 dy, float dx, float native_scale,
	float4 hi, float4 lo, float4 old_hi, float4 old_lo, float4 spatial, float4 fallback)
{
	float stride = max(1.0f, floor(native_scale + 0.5f)) * dx;
	float margin = stride + 0.5f * dx;
	if (p0.x < margin || p0.x > 1.0f - margin || max(nm_diff(hi.rgb, old_hi.rgb), nm_diff(lo.rgb, old_lo.rgb)) < 0.035f)
		return fallback;

	float2 x = float2(stride, 0.0f);
	float4 hl = Texture.SampleLevel(Sampler, p0 - dy - x, 0);
	float4 hr = Texture.SampleLevel(Sampler, p0 - dy + x, 0);
	float4 ll = Texture.SampleLevel(Sampler, p0 + dy - x, 0);
	float4 lr = Texture.SampleLevel(Sampler, p0 + dy + x, 0);
	float texture_detail = max(max(nm_diff(hl.rgb, hr.rgb), nm_diff(ll.rgb, lr.rgb)), nm_diff(hi.rgb, lo.rgb));
	if (texture_detail < 0.045f)
		return fallback;

	float zero = (2.0f * (nm_diff(hi.rgb, old_hi.rgb) + nm_diff(lo.rgb, old_lo.rgb)) +
		nm_diff(hl.rgb, Texture.SampleLevel(Sampler, p2 - dy - x, 0).rgb) + nm_diff(hr.rgb, Texture.SampleLevel(Sampler, p2 - dy + x, 0).rgb) +
		nm_diff(ll.rgb, Texture.SampleLevel(Sampler, p2 + dy - x, 0).rgb) + nm_diff(lr.rgb, Texture.SampleLevel(Sampler, p2 + dy + x, 0).rgb)) * 0.125f;
	if (zero < 0.035f)
		return fallback;

	float best = 2.0f;
	float second = 2.0f;
	float4 best_color = fallback;
	float4 second_color = fallback;
	bool found = false;
	for (int shift = -8; shift <= 8; shift++)
	{
		if (shift == 0)
			continue;
		float2 d = float(shift) * x;
		if (p0.x + 3.0f * d.x < 0.5f * dx || p0.x + 3.0f * d.x > 1.0f - 0.5f * dx ||
			p0.x + 2.0f * d.x < margin || p0.x + 2.0f * d.x > 1.0f - margin)
			continue;
		float2 q = p2 + 2.0f * d;
		float rows = nm_diff(hi.rgb, Texture.SampleLevel(Sampler, q - dy, 0).rgb) + nm_diff(lo.rgb, Texture.SampleLevel(Sampler, q + dy, 0).rgb);
		if (rows > 0.12f || rows * 0.25f >= zero - 0.02f)
			continue;
		// Reject on the opposite field history before the four additional support reads.
		float4 prediction = Texture.SampleLevel(Sampler, p1 + d, 0);
		float4 older = Texture.SampleLevel(Sampler, p3 + 3.0f * d, 0);
		float agreement = nm_diff(prediction.rgb, older.rgb);
		if (agreement > 0.045f)
			continue;
		float side_l = nm_diff(hl.rgb, Texture.SampleLevel(Sampler, q - dy - x, 0).rgb) + nm_diff(ll.rgb, Texture.SampleLevel(Sampler, q + dy - x, 0).rgb);
		float side_r = nm_diff(hr.rgb, Texture.SampleLevel(Sampler, q - dy + x, 0).rgb) + nm_diff(lr.rgb, Texture.SampleLevel(Sampler, q + dy + x, 0).rgb);
		float cost = (2.0f * rows + side_l + side_r) * 0.125f;
		if (cost > 0.055f || zero - cost < 0.025f || max(side_l, side_r) > 0.22f)
			continue;
		float score = cost + 0.5f * agreement + 0.0007f * abs(float(shift));
		// A high-confidence motion match can recover thin detail missing from the current field.
		if (score > 0.025f && nm_diff(prediction.rgb, spatial.rgb) > 0.22f)
			continue;
		if (score < best)
		{
			if (found)
			{
				second = best;
				second_color = best_color;
			}
			best = score;
			best_color = prediction;
			found = true;
		}
		else if (score < second)
		{
			second = score;
			second_color = prediction;
		}
	}

	if (!found || best >= 0.042f)
		return fallback;
	if (second - best < 0.012f && nm_diff(best_color.rgb, second_color.rgb) > 0.035f)
		return fallback;
	return best_color;
}

float4 nm4_reconstruct(int variant, bool warming_up, int vpos, int field, float2 iptr,
	float2 p0, float2 p1, float2 p2, float2 p3, float2 dy, float sensitivity, float dx, float native_scale)
{
	// Current field is copied verbatim; this is never a delayed output field.
	if ((vpos & 1) == field)
		return Texture.SampleLevel(Sampler, p0, 0);
	// Never read across a half-height history bank at the top or bottom.
	if (iptr.y < dy.y || iptr.y > 0.5f - dy.y)
	{
		float2 offset = iptr.y < dy.y ? dy : -dy;
		float4 neighbor = Texture.SampleLevel(Sampler, p0 + offset, 0);
		if (warming_up)
			return neighbor;
		float4 previous = Texture.SampleLevel(Sampler, p1, 0);
		if (nm_diff(neighbor.rgb, Texture.SampleLevel(Sampler, p2 + offset, 0).rgb) == 0.0f && nm_diff(previous.rgb, Texture.SampleLevel(Sampler, p3, 0).rgb) == 0.0f)
			return previous;
		return neighbor;
	}

	float4 hi = Texture.SampleLevel(Sampler, p0 - dy, 0);
	float4 lo = Texture.SampleLevel(Sampler, p0 + dy, 0);
	if (warming_up)
		return nm4_wide_spatial(p0, dy, dx, hi, lo);

	float4 center = Texture.SampleLevel(Sampler, p1, 0);
	float4 old_hi = Texture.SampleLevel(Sampler, p2 - dy, 0);
	float4 old_lo = Texture.SampleLevel(Sampler, p2 + dy, 0);
	float4 old_center = Texture.SampleLevel(Sampler, p3, 0);
	float mh = nm_diff(hi.rgb, old_hi.rgb);
	float ml = nm_diff(lo.rgb, old_lo.rgb);
	float mc = nm_diff(center.rgb, old_center.rgb);
	float motion = max(max(mh, ml), mc);
	if (motion == 0.0f)
		return center;

	float4 spatial = nm4_wide_spatial(p0, dy, dx, hi, lo);
	bool symmetric = variant == 6;
	// Only in the uncertain range, reinforce motion supported on both horizontal sides.
	// Preserve an isolated static pixel and avoid an extra detector pass on obvious motion.
	if (symmetric && motion < sensitivity && p0.x >= 1.5f * dx && p0.x <= 1.0f - 1.5f * dx)
	{
		float2 x = float2(dx, 0.0f);
		float left = max(max(nm_diff(Texture.SampleLevel(Sampler, p0 - dy - x, 0).rgb, Texture.SampleLevel(Sampler, p2 - dy - x, 0).rgb),
			nm_diff(Texture.SampleLevel(Sampler, p0 + dy - x, 0).rgb, Texture.SampleLevel(Sampler, p2 + dy - x, 0).rgb)),
			nm_diff(Texture.SampleLevel(Sampler, p1 - x, 0).rgb, Texture.SampleLevel(Sampler, p3 - x, 0).rgb));
		float right = max(max(nm_diff(Texture.SampleLevel(Sampler, p0 - dy + x, 0).rgb, Texture.SampleLevel(Sampler, p2 - dy + x, 0).rgb),
			nm_diff(Texture.SampleLevel(Sampler, p0 + dy + x, 0).rgb, Texture.SampleLevel(Sampler, p2 + dy + x, 0).rgb)),
			nm_diff(Texture.SampleLevel(Sampler, p1 + x, 0).rgb, Texture.SampleLevel(Sampler, p3 + x, 0).rgb));
		motion = max(motion, 0.75f * min(left, right));
	}

	float weight = smoothstep(0.012f, max(0.04f, sensitivity), motion);
	float comb = (1.0f - smoothstep(0.035f, 0.12f, nm_diff(hi.rgb, lo.rgb))) *
		smoothstep(0.025f, 0.095f, nm_diff(center.rgb, spatial.rgb)) * smoothstep(0.006f, 0.035f, motion);
	float4 fallback = lerp(center, spatial, max(weight, comb));
	// If a moving high-contrast edge is still blended ambiguously, re-use the
	// tested V3 locally-flat pixel-color guard. Confident wide edges are left alone.
	if (motion >= sensitivity && nm_diff(hi.rgb, lo.rgb) > 0.06f &&
		min(nm_diff(spatial.rgb, hi.rgb), nm_diff(spatial.rgb, lo.rgb)) > 0.035f)
		fallback = nm_pixel_spatial(p0, dy, dx, hi, lo, center, fallback, false);
	// No costly prediction for weak motion. Wide uses the existing V3 search;
	// Symmetric adds a stricter, balanced neighborhood test.
	if (motion < 0.035f)
		return fallback;
	if (!symmetric)
		return nm_compensate(p0, p1, p2, p3, dy, dx, native_scale, hi, lo, old_hi, old_lo, spatial, fallback);
	return nm4_symmetric_predict(p0, p1, p2, p3, dy, dx, native_scale, hi, lo, old_hi, old_lo, spatial, fallback);
}

float4 nm4_entry(PS_INPUT input, int variant)
{
	// we use the contents of the MAD frame buffer to reconstruct the missing lines from the current
	// field.

	const int code = int(ZrH.x);
	const int idx = code & 3;
	const int    field       = idx & 1;                             // current field
	const int    vpos        = int(input.p.y);                      // vertical position of destination texture
	const float  sensitivity = ZrH.w;                               // passed from CPU, higher values mean more likely to use weave
	const float3 motion_thr  = float3(1.0, 1.0, 1.0) * sensitivity; //
	const float2 bofs        = float2(0.0f, 0.5f);                  // position of the bank 1 relative to source texture size
	const float2 vscale      = float2(1.0f, 0.5f);                  // scaling factor from source to destination texture
	const float2 lofs        = float2(0.0f, ZrH.y) * vscale;        // distance between two adjacent lines relative to source texture size
	const float2 iptr        = input.t * vscale;                    // pointer to the current pixel in the source texture

	float2 p_t0; // pointer to current pixel (missing or not) from most recent frame
	float2 p_t1; // pointer to current pixel (missing or not) from one frame back
	float2 p_t2; // pointer to current pixel (missing or not) from two frames back
	float2 p_t3; // pointer to current pixel (missing or not) from three frames back

	switch (idx)
	{
		case 1:
			p_t0 = iptr;
			p_t1 = iptr;
			p_t2 = iptr + bofs;
			p_t3 = iptr + bofs;
			break;
		case 2:
			p_t0 = iptr + bofs;
			p_t1 = iptr;
			p_t2 = iptr;
			p_t3 = iptr + bofs;
			break;
		case 3:
			p_t0 = iptr + bofs;
			p_t1 = iptr + bofs;
			p_t2 = iptr;
			p_t3 = iptr;
			break;
		default:
			p_t0 = iptr;
			p_t1 = iptr + bofs;
			p_t2 = iptr + bofs;
			p_t3 = iptr;
			break;
	}

	uint width, height;
	Texture.GetDimensions(width, height);
	return nm4_reconstruct(variant, (code & 32) != 0, vpos, field, iptr,
		p_t0, p_t1, p_t2, p_t3, lofs, sensitivity, 1.0f / float(width), ZrH.z);
}

float4 ps_main5(PS_INPUT input) : SV_Target0
{
	return nm4_entry(input, 5);
}

float4 ps_main6(PS_INPUT input) : SV_Target0
{
	return nm4_entry(input, 6);
}
