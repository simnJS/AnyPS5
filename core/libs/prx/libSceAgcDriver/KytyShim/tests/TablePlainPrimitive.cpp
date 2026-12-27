#include "graphics/host_gpu/renderer/render.h"

#include <cstdio>

extern "C" int RunKytyTablePlainPrimitiveTest(int, char**) {
	using namespace Libs::Graphics;
	using Prim = Prospero::PrimitiveType;

	int failures = 0;
	const auto check = [&](bool ok, const char* msg) {
		if (!ok) {
			std::fprintf(stderr, "FAILED: %s\n", msg);
			++failures;
		}
	};

	check(TablePlainTrianglePrimitive(Prim::kTriList), "kTriList should be accepted");
	check(TablePlainTrianglePrimitive(Prim::kTriStrip), "kTriStrip should be accepted");
	check(!TablePlainTrianglePrimitive(Prim::kNone), "kNone should be rejected");
	check(!TablePlainTrianglePrimitive(Prim::kPointList), "kPointList should be rejected");
	check(!TablePlainTrianglePrimitive(Prim::kLineList), "kLineList should be rejected");
	check(!TablePlainTrianglePrimitive(Prim::kLineStrip), "kLineStrip should be rejected");
	check(!TablePlainTrianglePrimitive(Prim::kTriFan), "kTriFan should be rejected");
	check(!TablePlainTrianglePrimitive(Prim::kPolygon), "kPolygon should be rejected");
	check(!TablePlainTrianglePrimitive(Prim::kPatch), "kPatch should be rejected");
	check(!TablePlainTrianglePrimitive(Prim::kRectList), "kRectList should be rejected");
	check(!TablePlainTrianglePrimitive(Prim::kRectListLegacy), "kRectListLegacy should be rejected");
	check(!TablePlainTrianglePrimitive(Prim::kQuadListLegacy), "kQuadListLegacy should be rejected");

	if (failures != 0) return 1;
	std::puts("kyty_shim_table_plain_primitive: ok");
	return 0;
}
