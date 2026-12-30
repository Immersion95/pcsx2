// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#ifdef VERTEX_SHADER

layout(location = 0) in vec4 a_pos;
layout(location = 1) in vec2 a_tex;

layout(location = 0) out vec2 v_tex;

void main()
{
	gl_Position = vec4(a_pos.x, -a_pos.y, a_pos.z, a_pos.w);
	v_tex = a_tex;
}

#endif

#ifdef FRAGMENT_SHADER

layout(location = 0) in vec2 v_tex;
layout(location = 0) out vec4 o_col0;

layout(push_constant) uniform cb0
{
	vec4 ZrH;
};

layout(set = 0, binding = 0) uniform sampler2D samp0;


// Weave shader
#ifdef ps_main0
void ps_main0()
{
	const int idx   = int(ZrH.x);          // buffer index passed from CPU
	const int field = idx & 1;             // current field
	const int vpos  = int(gl_FragCoord.y); // vertical position of destination texture

	if ((vpos & 1) == field)
		o_col0 = textureLod(samp0, v_tex, 0);
	else
		discard;
}
#endif


// Bob shader
#ifdef ps_main1
void ps_main1()
{
	o_col0 = textureLod(samp0, v_tex, 0);
}
#endif


// Blend shader
#ifdef ps_main2
void ps_main2()
{
	vec2 vstep = vec2(0.0f, ZrH.y);
	vec4 c0 = textureLod(samp0, v_tex - vstep, 0);
	vec4 c1 = textureLod(samp0, v_tex, 0);
	vec4 c2 = textureLod(samp0, v_tex + vstep, 0);

	o_col0 = (c0 + c1 * 2.0f + c2) / 4.0f;
}
#endif


// MAD shader - buffering
#ifdef ps_main3
void ps_main3()
{
	// We take half the lines from the current frame and stores them in the MAD frame buffer.
	// the MAD frame buffer is split in 2 consecutive banks of 2 fields each, the fields in each bank
	// are interleaved (top field at even lines and bottom field at odd lines).
	// When the source texture has an odd vres, the first line of bank 1 would be an odd index
	// causing the wrong lines to be discarded, so a vertical offset (lofs) is added to the vertical
	// position of the destination texture to force the proper field alignment

	const int  idx    = int(ZrH.x);                               // buffer index passed from CPU
	const int  bank   = idx >> 1;                                 // current bank
	const int  field  = idx & 1;                                  // current field
	const int  vres   = int(ZrH.z) >> 1;                          // vertical resolution of source texture
	const int  lofs   = ((((vres + 1) >> 1) << 1) - vres) & bank; // line alignment offset for bank 1
	const int  vpos   = int(gl_FragCoord.y) + lofs;               // vertical position of destination texture

	// if the index of current destination line belongs to the current fiels we update it, otherwise
	// we leave the old line in the destination buffer
	if ((vpos & 1) == field)
		o_col0 = textureLod(samp0, v_tex, 0);
	else
		discard;
}
#endif


// MAD shader - reconstruction
#ifdef ps_main4

// Experimental causal MAD variants. All use the current field and past fields only.
// Thresholds are in normalized RGB units; quality/performance needs proper testing on real games.
float nm_diff(vec3 a, vec3 b)
{
	vec3 d = abs(a - b);
	return max(max(d.x, d.y), d.z);
}

// Confidence-gated edge-directed interpolation. Compare three aligned pairs,
// rather than choosing a diagonal from a single potentially misleading pixel.
vec4 nm_edge(vec2 p, vec2 dy, float dx, vec4 hi, vec4 lo)
{
	vec4 vertical = (hi + lo) * 0.5f;
	if (nm_diff(hi.rgb, lo.rgb) < 0.02f || p.x < 2.5f * dx || p.x > 1.0f - 2.5f * dx)
		return vertical;

	vec2 x = vec2(dx, 0.0f);
	vec4 hm1 = textureLod(samp0, p - dy - x, 0);
	vec4 hp1 = textureLod(samp0, p - dy + x, 0);
	vec4 lm1 = textureLod(samp0, p + dy - x, 0);
	vec4 lp1 = textureLod(samp0, p + dy + x, 0);
	vec4 hm2 = textureLod(samp0, p - dy - 2.0f * x, 0);
	vec4 hp2 = textureLod(samp0, p - dy + 2.0f * x, 0);
	vec4 lm2 = textureLod(samp0, p + dy - 2.0f * x, 0);
	vec4 lp2 = textureLod(samp0, p + dy + 2.0f * x, 0);

	float cv = (nm_diff(hm1.rgb, lm1.rgb) + 2.0f * nm_diff(hi.rgb, lo.rgb) + nm_diff(hp1.rgb, lp1.rgb)) * 0.25f;
	float ca = (nm_diff(hm2.rgb, lo.rgb) + 2.0f * nm_diff(hm1.rgb, lp1.rgb) + nm_diff(hi.rgb, lp2.rgb)) * 0.25f;
	float cb = (nm_diff(hi.rgb, lm2.rgb) + 2.0f * nm_diff(hp1.rgb, lm1.rgb) + nm_diff(hp2.rgb, lo.rgb)) * 0.25f;
	float best = min(ca, cb);
	if (best + 0.012f >= cv * 0.8f)
		return vertical;

	vec4 diagonal = ca < cb ? (hm1 + lp1) * 0.5f : (hp1 + lm1) * 0.5f;
	float confidence = smoothstep(0.012f, 0.07f, cv - best) * smoothstep(0.005f, 0.03f, abs(ca - cb));
	return mix(vertical, diagonal, confidence);
}

// Select a real source color on high-contrast, locally flat pixel-art edges.
// Continuous-tone areas keep the softer reconstruction: no sharpening halo.
vec4 nm_pixel_spatial(vec2 p, vec2 dy, float dx, vec4 hi, vec4 lo, vec4 previous, vec4 soft, bool strict)
{
	// Strict mode never synthesizes an intermediate color, including during warm-up.
	vec4 nearest = nm_diff(hi.rgb, soft.rgb) + 0.1f * nm_diff(hi.rgb, previous.rgb) <=
		nm_diff(lo.rgb, soft.rgb) + 0.1f * nm_diff(lo.rgb, previous.rgb) ? hi : lo;
	if (nm_diff(hi.rgb, lo.rgb) < 0.06f || p.x < 2.5f * dx || p.x > 1.0f - 2.5f * dx)
		return strict ? nearest : soft;

	vec2 x = vec2(dx, 0.0f);
	vec4 hm = textureLod(samp0, p - dy - x, 0);
	vec4 hp = textureLod(samp0, p - dy + x, 0);
	vec4 lm = textureLod(samp0, p + dy - x, 0);
	vec4 lp = textureLod(samp0, p + dy + x, 0);
	// Require actual repeated source colors, not just a smooth gradient.
	float hflat = min(nm_diff(hi.rgb, hm.rgb), nm_diff(hi.rgb, hp.rgb));
	float lflat = min(nm_diff(lo.rgb, lm.rgb), nm_diff(lo.rgb, lp.rgb));
	if (!strict && (hflat > 0.008f || lflat > 0.008f))
		return soft;

	vec4 h2m = textureLod(samp0, p - dy - 2.0f * x, 0);
	vec4 h2p = textureLod(samp0, p - dy + 2.0f * x, 0);
	vec4 l2m = textureLod(samp0, p + dy - 2.0f * x, 0);
	vec4 l2p = textureLod(samp0, p + dy + 2.0f * x, 0);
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
vec4 nm_compensate(vec2 p0, vec2 p1, vec2 p2, vec2 p3, vec2 dy, float dx, float native_scale,
	vec4 hi, vec4 lo, vec4 old_hi, vec4 old_lo, vec4 spatial, vec4 fallback)
{
	float stride = max(1.0f, floor(native_scale + 0.5f)) * dx;
	if (p0.x < stride + 0.5f * dx || p0.x > 1.0f - stride - 0.5f * dx)
		return fallback;
	if (max(nm_diff(hi.rgb, old_hi.rgb), nm_diff(lo.rgb, old_lo.rgb)) < 0.035f)
		return fallback;

	vec2 side = vec2(stride, 0.0f);
	vec4 ul = textureLod(samp0, p0 - dy - side, 0);
	vec4 lr = textureLod(samp0, p0 + dy + side, 0);
	float zero = (nm_diff(hi.rgb, old_hi.rgb) + nm_diff(lo.rgb, old_lo.rgb) +
		nm_diff(ul.rgb, textureLod(samp0, p2 - dy - side, 0).rgb) +
		nm_diff(lr.rgb, textureLod(samp0, p2 + dy + side, 0).rgb)) * 0.25f;
	if (zero < 0.035f)
		return fallback;

	// A smooth brightness ramp is not reliable displacement evidence.
	if (max(nm_diff(hi.rgb, ul.rgb), nm_diff(lo.rgb, lr.rgb)) < 0.025f &&
		nm_diff(hi.rgb, lo.rgb) < 0.06f)
		return fallback;

	float best = 2.0f;
	float conflict = 2.0f;
	vec4 best_color = fallback;
	bool found = false;
	for (int shift = -8; shift <= 8; shift++)
	{
		if (shift == 0 || abs(shift) == 7)
			continue;

		vec2 d = vec2(float(shift) * stride, 0.0f);
		// Check both field history samples and all matching neighborhood taps.
		if (p0.x + 3.0f * d.x < 0.5f * dx || p0.x + 3.0f * d.x > 1.0f - 0.5f * dx ||
			p0.x + 2.0f * d.x < stride + 0.5f * dx || p0.x + 2.0f * d.x > 1.0f - stride - 0.5f * dx)
			continue;
		vec2 q = p2 + 2.0f * d;
		float rows = nm_diff(hi.rgb, textureLod(samp0, q - dy, 0).rgb) + nm_diff(lo.rgb, textureLod(samp0, q + dy, 0).rgb);
		// Most invalid shifts fail after only two texture reads.
		if (rows > 0.14f)
			continue;
		float cost = (rows + nm_diff(ul.rgb, textureLod(samp0, q - dy - side, 0).rgb) +
			nm_diff(lr.rgb, textureLod(samp0, q + dy + side, 0).rgb)) * 0.25f;
		if (cost > 0.06f || zero - cost < 0.025f)
			continue;

		vec4 prediction = textureLod(samp0, p1 + d, 0);
		vec4 older = textureLod(samp0, p3 + 3.0f * d, 0);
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

vec4 nm_reconstruct(int variant, bool warming_up, int vpos, int field, vec2 iptr,
	vec2 p0, vec2 p1, vec2 p2, vec2 p3, vec2 dy, float sensitivity, float dx, float native_scale)
{
	// Never modify scanlines actually supplied by the current field.
	if ((vpos & 1) == field)
		return textureLod(samp0, p0, 0);
	// At the outer rows, weave if stable; otherwise use the single valid current-field neighbor.
	// Never sample across the boundary between the two field banks.
	if (iptr.y < dy.y || iptr.y > 0.5f - dy.y)
	{
		vec2 offset = iptr.y < dy.y ? dy : -dy;
		vec4 neighbor = textureLod(samp0, p0 + offset, 0);
		if (warming_up)
			return neighbor;

		vec4 previous = textureLod(samp0, p1, 0);
		if (nm_diff(neighbor.rgb, textureLod(samp0, p2 + offset, 0).rgb) == 0.0f &&
			nm_diff(previous.rgb, textureLod(samp0, p3, 0).rgb) == 0.0f)
			return previous;
		return neighbor;
	}

	vec4 hi = textureLod(samp0, p0 - dy, 0);
	vec4 lo = textureLod(samp0, p0 + dy, 0);
	if (warming_up)
	{
		vec4 edge = nm_edge(p0, dy, dx, hi, lo);
		return variant == 3 ? nm_pixel_spatial(p0, dy, dx, hi, lo, hi, edge, true) : edge;
	}

	vec4 center = textureLod(samp0, p1, 0);
	vec4 old_hi = textureLod(samp0, p2 - dy, 0);
	vec4 old_lo = textureLod(samp0, p2 + dy, 0);
	vec4 old_center = textureLod(samp0, p3, 0);
	float mh = nm_diff(hi.rgb, old_hi.rgb);
	float ml = nm_diff(lo.rgb, old_lo.rgb);
	float mc = nm_diff(center.rgb, old_center.rgb);
	float motion = max(max(mh, ml), mc);
	if (motion == 0.0f)
		return center;

	float vertical_diff = nm_diff(hi.rgb, lo.rgb);
	float center_diff = nm_diff(hi.rgb, center.rgb);
	if (variant == 1)
	{
		// Mod 1: the original FastMAD decisions, except directional interpolation
		// replaces its two-line vertical average in both reconstruction branches.
		bool reconstruct = motion > sensitivity ||
			(vertical_diff < sensitivity && center_diff - sensitivity >= (vertical_diff - sensitivity) * 0.90f);
		return reconstruct ? nm_edge(p0, dy, dx, hi, lo) : center;
	}

	vec4 spatial = nm_edge(p0, dy, dx, hi, lo);
	// Mod 2: smooth motion confidence with an extra anti-comb test in flat areas.
	float weight = smoothstep(0.015f, sensitivity, motion);
	float comb = (1.0f - smoothstep(0.04f, 0.12f, vertical_diff)) *
		smoothstep(0.02f, 0.09f, nm_diff(center.rgb, spatial.rgb)) *
		smoothstep(0.005f, 0.045f, motion);
	vec4 result = mix(center, spatial, max(weight, comb));
	if (variant == 2)
		return result;

	// Predict the missing sample's color one field ahead by extrapolating
	// the previous opposite-field trend, only where both known rows corroborate it.
	vec3 dh = hi.rgb - old_hi.rgb;
	vec3 dl = lo.rgb - old_lo.rgb;
	vec3 dc = center.rgb - old_center.rgb;
	vec3 drift = (dh + dl) * 0.5f;
	float consistency = max(nm_diff(dh, dl), nm_diff(dc, drift));
	float confidence = (1.0f - smoothstep(0.025f, 0.12f, consistency)) *
		smoothstep(0.015f, 0.08f, motion) * (1.0f - smoothstep(0.16f, 0.30f, motion));
	vec3 predicted = clamp(center.rgb + 0.5f * dc, vec3(0.0f, 0.0f, 0.0f), vec3(1.0f, 1.0f, 1.0f));
	vec3 guarded = clamp(predicted, max(vec3(0.0f, 0.0f, 0.0f), spatial.rgb - 0.12f),
		min(vec3(1.0f, 1.0f, 1.0f), spatial.rgb + 0.12f));
	result.rgb = mix(result.rgb, guarded, confidence * 0.85f);
	// Mod 3 V2: strict pixel-art mode, with no interpolated colors.
	// Mod 4 V2: preserve discrete colors on edges while retaining smooth gradients.
	bool strict = variant == 3;
	vec4 fallback = nm_pixel_spatial(p0, dy, dx, hi, lo, center, strict ? spatial : result, strict);

	// Coherent brightness changes (fades) are not displacement evidence.
	if (consistency < 0.015f && motion < 0.20f)
		return strict ? fallback : result;

	return nm_compensate(p0, p1, p2, p3, dy, dx, native_scale, hi, lo, old_hi, old_lo, spatial, fallback);
}

void ps_main4()
{
	// we use the contents of the MAD frame buffer to reconstruct the missing lines from the current
	// field.

	const int code = int(ZrH.x);
	const int idx = code & 3;
	const int variant = (code >> 2) & 7;
	const int   bank         = idx >> 1;                           // current bank
	const int   field        = idx & 1;                            // current field
	const int   vpos         = int(gl_FragCoord.y);                // vertical position of destination texture
	const float sensitivity  = ZrH.w;                              // passed from CPU, higher values mean more likely to use weave
	const vec3  motion_thr   = vec3(1.0, 1.0, 1.0) * sensitivity;  //
	const vec2  bofs         = vec2(0.0f, 0.5f);                   // position of the bank 1 relative to source texture size
	const vec2  vscale       = vec2(1.0f, 0.5f);                   // scaling factor from source to destination texture
	const vec2  lofs         = vec2(0.0f, ZrH.y) * vscale;         // distance between two adjacent lines relative to source texture size
	const vec2  iptr         = v_tex * vscale;                     // pointer to the current pixel in the source texture

	vec2 p_t0; // pointer to current pixel (missing or not) from most recent frame
	vec2 p_t1; // pointer to current pixel (missing or not) from one frame back
	vec2 p_t2; // pointer to current pixel (missing or not) from two frames back
	vec2 p_t3; // pointer to current pixel (missing or not) from three frames back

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
		o_col0 = nm_reconstruct(variant, (code & 32) != 0, vpos, field, iptr,
			p_t0, p_t1, p_t2, p_t3, lofs, sensitivity, 1.0f / float(textureSize(samp0, 0).x), ZrH.z);
		return;
	}

	// calculating motion, only relevant for missing lines where the "center line" is pointed by p_t1

	vec4 hn = textureLod(samp0, p_t0 - lofs, 0); // new high pixel
	vec4 cn = textureLod(samp0, p_t1, 0);        // new center pixel
	vec4 ln = textureLod(samp0, p_t0 + lofs, 0); // new low pixel

	vec4 ho = textureLod(samp0, p_t2 - lofs, 0); // old high pixel
	vec4 co = textureLod(samp0, p_t3, 0);        // old center pixel
	vec4 lo = textureLod(samp0, p_t2 + lofs, 0); // old low pixel

	vec3 mh = hn.rgb - ho.rgb; // high pixel motion
	vec3 mc = cn.rgb - co.rgb; // center pixel motion
	vec3 ml = ln.rgb - lo.rgb; // low pixel motion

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

	if ((vpos & 1) == field) // output coordinate present on current field
	{
		// output coordinate present on current field
		o_col0 = textureLod(samp0, p_t0, 0);
	}
	else if ((iptr.y > 0.5f - lofs.y) || (iptr.y < 0.0 + lofs.y))
	{
		// top and bottom lines are always weaved
		o_col0 = cn;
	}
	else
	{
		// missing line needs to be reconstructed
		if(((mh_max > 0.0f) || (ml_max > 0.0f)) || (mc_max > 0.0f))
			// high motion -> interpolate pixels above and below
			o_col0 = (hn + ln) / 2.0f;
		else
		{
			// Check if it's completely static first, we don't need to mess with any of that.
			if((mh_max != -motion_thr.x) || (ml_max != -motion_thr.x) || (mc_max != -motion_thr.x))
			{
				// Check the diff with the above and below lines, if the difference is smaller between the new high and low lines
				// compared to the new centre line and the high line (with some threshold of about 25 color steps), then reconstruct.
				vec3 mhln = hn.rgb - ln.rgb;
				vec3 mchn = hn.rgb - cn.rgb;

				mhln = max(mhln, -mhln) - motion_thr;
				mchn = max(mchn, -mchn) - motion_thr;

				float mhln_max = max(max(mhln.x, mhln.y), mhln.z);
				float mchn_max = max(max(mchn.x, mchn.y), mchn.z);

				// The new centre line is a fair chunk different from those surrounding it, so quite likely incorrect.
				if (mhln_max < 0.0f && mchn_max >= (mhln_max * 0.90f))
					o_col0 = (hn + ln) / 2.0f;
				else
					// low motion -> weave
					o_col0 = cn;
			}
			else
				// low motion -> weave
				o_col0 = cn;
		}
	}
}
#endif

#endif
