#pragma once

#include "rasterizer/kernels.h"
#include "rasterizer/lens.cuh"
#include "rasterizer/tile_walk.cuh"

// Tiles of a panorama. The image is periodic in x: a splat reaches the tiles of its nearest copy (x or x +- W). Beyond
// kPolarSine of latitude a splat lives in the equidistant plane around its pole (lens.cuh), where it stays an ellipse;
// a negative opacity in Mean2DConicOpacity marks it. Every tile maps that ellipse to its own pixels with the affine
// map from pixels to the plane at the tile centre, so blending and its gradient see an ordinary splat.

struct PanoramaTile
{
	float width;
	float2 centre;  // pixel position the tile offsets refer to
	float2 plane;   // the same point in the polar plane, in pixels
	float a00, a01, a10, a11;  // d plane / d pixel
	float inv_det;
};

__device__ __forceinline__ PanoramaTile panoramaTile(const float2 centre, const float W, const float H)
{
	const float inv_fx = 2.0f * kPi / W;
	const float y = centre.y - 0.5f * (H - 1.0f);
	const float side = y >= 0.0f ? 1.0f : -1.0f;
	// Half a pixel keeps the map invertible for a partly filled last row of tiles.
	const float r = fmaxf(0.5f * H - fabsf(y), 0.5f);
	float s, c;
	sincosf((centre.x - 0.5f * (W - 1.0f)) * inv_fx, &s, &c);
	const float stretch = r * inv_fx;
	return {W, centre, {r * s, r * c}, stretch * c, -side * s, -stretch * s, -side * c, -side / stretch};
}

__device__ __forceinline__ bool polarSplat(const float signed_opacity)
{
	return signed_opacity < 0.0f;
}

// Position and conic of a splat in the pixels of a tile.
__device__ __forceinline__ void splatInTile(const PanoramaTile& t, float2& xy, float4& conic)
{
	if (!polarSplat(conic.w))
	{
		xy.x += t.width * floorf((t.centre.x - xy.x) / t.width + 0.5f);
		return;
	}
	const float ex = t.plane.x - xy.x, ey = t.plane.y - xy.y;
	xy = {t.centre.x - (t.a11 * ex - t.a01 * ey) * t.inv_det, t.centre.y - (t.a00 * ey - t.a10 * ex) * t.inv_det};
	const float a = conic.x, b = conic.y, c = conic.z;
	conic = {t.a00 * t.a00 * a + 2.0f * t.a00 * t.a10 * b + t.a10 * t.a10 * c,
		t.a00 * t.a01 * a + (t.a00 * t.a11 + t.a01 * t.a10) * b + t.a10 * t.a11 * c,
		t.a01 * t.a01 * a + 2.0f * t.a01 * t.a11 * b + t.a11 * t.a11 * c, -conic.w};
}

__device__ __forceinline__ int2 nearestCopyColumns(const float x, const float W)
{
	constexpr float kInv = 1.0f / BLOCK_X, kCentre = BLOCK_X / 2;
	return {(int)ceilf((x - 0.5f * W - kCentre) * kInv), (int)ceilf((x + 0.5f * W - kCentre) * kInv)};
}

__device__ __forceinline__ float2 panoramaCopy(const float2 p, const float W, const int copy)
{
	return {copy == 0 ? p.x : p.x < 0.5f * W ? p.x + W : p.x - W, p.y};
}

__device__ __forceinline__ TileWalkGeometry prepareCopyWalk(const float2 copy, const float4 con_o, const dim3 grid,
	const float compact_box_mult, const float2 last_pixel)
{
	return prepareTileWalk(copy, con_o, grid, compact_box_mult, last_pixel,
		nearestCopyColumns(copy.x, last_pixel.x + 1.0f));
}

// Smallest value of the conic centred at -d over the pixels [-BLOCK / 2, BLOCK / 2] of a tile.
__device__ __forceinline__ float conicMinimum(const float3 q, const float2 d)
{
	constexpr float hx = BLOCK_X / 2, hy = BLOCK_Y / 2;
	const float x0 = d.x - hx, x1 = d.x + hx, y0 = d.y - hy, y1 = d.y + hy;
	if (x0 <= 0.0f && x1 >= 0.0f && y0 <= 0.0f && y1 >= 0.0f)
		return 0.0f;
	const auto value = [&](const float x, const float y) { return q.x * x * x + 2.0f * q.y * x * y + q.z * y * y; };
	const auto at_x = [&](const float x) { return value(x, fminf(fmaxf(-q.y * x / fmaxf(q.z, 1e-30f), y0), y1)); };
	const auto at_y = [&](const float y) { return value(fminf(fmaxf(-q.y * y / fmaxf(q.x, 1e-30f), x0), x1), y); };
	return fminf(fminf(at_x(x0), at_x(x1)), fminf(at_y(y0), at_y(y1)));
}

// Tiles a splat of a polar plane reaches: by row the longitudes of its bounding circle, then a test per tile.
struct PolarWalk
{
	bool valid;
	float side;
	float2 p;
	float4 con_o;
	float W, H, fx;
	float t, radius, radius2, R, x0;
	int row_lo, row_hi;  // inclusive

	// Columns reached at a row as centre -+ half, in pixels; false: none.
	__device__ __forceinline__ bool row(const int tile_y, float& centre_y, float& half) const
	{
		centre_y = (float)(tile_y * BLOCK_Y + BLOCK_Y / 2);
		if ((centre_y - 0.5f * (H - 1.0f) >= 0.0f) != (side > 0.0f))
			return false;
		const float r0 = side > 0.0f ? H - 0.5f - centre_y : centre_y + 0.5f;
		const float ra = fmaxf(r0 - BLOCK_Y / 2, 0.0f), rb = r0 + BLOCK_Y / 2;
		half = W;
		if (R <= radius && ra <= radius - R)
			return true;
		// Between the radii ra and rb the circle is widest at the tangent from the pole, or at the end next to it.
		const float r = R > radius ? fminf(fmaxf(sqrtf(R * R - radius2), ra), rb) : ra;
		const float cosine = (r * r + R * R - radius2) / (2.0f * r * R);
		if (cosine >= 1.0f)
			return false;
		half = cosine <= -1.0f ? W : fx * acosf(cosine) + 1.0f;
		return true;
	}
	__device__ __forceinline__ bool reaches(const int tile_x, const float centre_y) const
	{
		const PanoramaTile tile = panoramaTile({(float)(tile_x * BLOCK_X + BLOCK_X / 2), centre_y}, W, H);
		float2 xy = p;
		float4 conic = con_o;
		splatInTile(tile, xy, conic);
		return conicMinimum({conic.x, conic.y, conic.z}, {tile.centre.x - xy.x, tile.centre.y - xy.y}) <= t;
	}
	// More tiles than one thread should test.
	__device__ __forceinline__ bool large() const
	{
		return (row_hi - row_lo + 1) * (R <= radius + BLOCK_Y ? W : fminf(2.0f * fx * radius / (R - radius), W))
			> (float)(FORWARD::kLargeSplatTiles * BLOCK_X);
	}
};

__device__ __forceinline__ PolarWalk preparePolarWalk(const float2 p, const float4 con_o, const dim3 grid,
	const float compact_box_mult, const float2 last_pixel, const float side)
{
	PolarWalk w;
	w.valid = false;
	const float det = con_o.x * con_o.z - con_o.y * con_o.y;
	w.t = compact_box_mult * log2Approx(-con_o.w * kInverseMinAlpha);
	if (!(con_o.x > 0.0f && det > 0.0f && w.t >= 0.0f && isfinite(w.t)))
		return w;
	w.side = side;
	w.p = p;
	w.con_o = con_o;
	w.W = last_pixel.x + 1.0f;
	w.H = last_pixel.y + 1.0f;
	w.fx = w.W / (2.0f * kPi);
	const float mean = 0.5f * (con_o.x + con_o.z), half_gap = 0.5f * (con_o.x - con_o.z);
	w.radius2 = w.t * (mean + sqrtf(half_gap * half_gap + con_o.y * con_o.y)) / det;
	w.radius = sqrtf(w.radius2);
	w.R = sqrtf(p.x * p.x + p.y * p.y);
	w.x0 = 0.5f * (w.W - 1.0f) + w.fx * atan2f(p.x, p.y);
	const float r_lo = fmaxf(w.R - w.radius, 0.0f), r_hi = fminf(w.R + w.radius, 0.5f * w.H);
	const float y_lo = side > 0.0f ? w.H - 0.5f - r_hi : r_lo - 0.5f, y_hi = side > 0.0f ? w.H - 0.5f - r_lo : r_hi - 0.5f;
	w.row_lo = max(0, (int)floorf(y_lo / BLOCK_Y));
	w.row_hi = min((int)grid.y - 1, (int)floorf(y_hi / BLOCK_Y));
	w.valid = true;
	return w;
}

template <TileWalkMode purpose>
__device__ inline uint32_t polarTiles(const PolarWalk& w, const dim3 grid, const PairKeyEmit emit)
{
	uint64_t key_without_tile = 0u;
	if constexpr (purpose == Emit)
		key_without_tile = packBinningKeyPayload(encodePackedSortDepth(emit.depth, emit.packed_begin_bit, emit.depth_scale),
			emit.idx, emit.packed_begin_bit, emit.packed_end_bit);
	uint32_t touched = 0u;
	for (int row = w.row_lo; row <= w.row_hi; ++row)
	{
		float centre_y, half;
		if (!w.row(row, centre_y, half))
			continue;
		const bool full = 2.0f * half + 2.0f * BLOCK_X >= w.W;
		for (int copy = full ? 0 : -1; copy <= (full ? 0 : 1); ++copy)
		{
			const float lo = full ? 0.0f : fmaxf(w.x0 - half + copy * w.W, 0.0f);
			const float hi = full ? w.W - 1.0f : fminf(w.x0 + half + copy * w.W, w.W - 1.0f);
			if (lo > hi)
				continue;
			const int column_hi = min((int)grid.x - 1, (int)(hi / BLOCK_X));
			for (int column = (int)(lo / BLOCK_X); column <= column_hi; ++column)
			{
				if (!w.reaches(column, centre_y))
					continue;
				if constexpr (purpose == Emit)
				{
					if (touched >= emit.max_emit)
						return touched;
					emit.keys[emit.off + touched] = key_without_tile
						| tileKey(emit.tile_base, (uint32_t)(row * (int)grid.x + column));
				}
				++touched;
			}
		}
	}
	return touched;
}

template <TileWalkMode purpose>
__device__ __forceinline__ uint32_t panoramaTiles(const float2 p, const float4 con_o, const dim3 grid,
	const float compact_box_mult, const float2 last_pixel, const float side, PairKeyEmit emit)
{
	if (polarSplat(con_o.w))
	{
		const PolarWalk w = preparePolarWalk(p, con_o, grid, compact_box_mult, last_pixel, side);
		return w.valid ? polarTiles<purpose>(w, grid, emit) : 0u;
	}
	uint32_t touched = 0u;
	for (int copy = 0; copy < 2; ++copy)
	{
		const float2 q = panoramaCopy(p, last_pixel.x + 1.0f, copy);
		const TileWalkGeometry g = prepareCopyWalk(q, con_o, grid, compact_box_mult, last_pixel);
		if (!g.valid)
			continue;
		const uint32_t n = processTiles<purpose>(g, con_o, q, grid, emit);
		const uint32_t written = min(n, emit.max_emit);
		emit.off += written;
		emit.max_emit -= written;
		touched += n;
	}
	return touched;
}

__device__ __forceinline__ void writePanoramaKeys(const float2 p, const float4 con_o, const dim3 grid,
	const float compact_box_mult, const float2 last_pixel, const float side, const PairKeyEmit emit)
{
	const uint32_t written = panoramaTiles<Emit>(p, con_o, grid, compact_box_mult, last_pixel, side, emit);
	if (written < emit.max_emit)
		padSentinels(emit.keys, emit.off, written, emit.max_emit, emit.packed_begin_bit, emit.packed_end_bit);
}

// Gradients summed over the pixels of a tile, from tile pixels to the polar plane. mean = dL / d position and
// (a, b, c) = the second moments sum w e e^T behind dL / d conic.
struct SplatTileGradient
{
	float mean_x, mean_y, a, b, c;
};

__device__ __forceinline__ SplatTileGradient planeGradient(const PanoramaTile& t, const SplatTileGradient& g)
{
	return {(t.a11 * g.mean_x - t.a10 * g.mean_y) * t.inv_det, (t.a00 * g.mean_y - t.a01 * g.mean_x) * t.inv_det,
		t.a00 * t.a00 * g.a + 2.0f * t.a00 * t.a01 * g.b + t.a01 * t.a01 * g.c,
		t.a00 * t.a10 * g.a + (t.a00 * t.a11 + t.a01 * t.a10) * g.b + t.a01 * t.a11 * g.c,
		t.a10 * t.a10 * g.a + 2.0f * t.a10 * t.a11 * g.b + t.a11 * t.a11 * g.c};
}
