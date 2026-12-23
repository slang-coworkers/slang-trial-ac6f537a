// A pair of comparisons on a member access, where a `<` is later followed by `>` and then `(`,
// must parse as comparisons and not as a generic application (`uv.y < a || uv.y > (a)` used to
// be read as `uv.y<a || uv.y>(a)`, failing with E39999 "expected a generic when using '<...>'"
// because the member access `uv.y` checks to a swizzle, which cannot be a generic).
// This test keeps both readings honest: comparisons on member accesses, and genuine generic
// applications on member accesses, must both work.

//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-cpu -output-using-type

//TEST_INPUT:ubuffer(data=[0 0 0 0 0 0 0 0], stride=4):out,name=outputBuffer
RWStructuredBuffer<uint> outputBuffer;

struct Params
{
    float lo;
}

struct GenHolder
{
    int pick<int N>()
    {
        return N;
    }
}

interface IHasVec
{
    property float2 v { get; }
}

struct VecHolder : IHasVec
{
    float2 vv;
    property float2 v { get { return vv; } }
}

[numthreads(1, 1, 1)]
void computeMain(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint index = 0;

    float2 uv = float2(0.25, 0.75);
    float a = 0.5;
    float ay = 0.2;

    // (0.75 < 0.5 || 0.75 > 0.5) == true
    // CHECK: 1
    outputBuffer[index++] = (uv.y < a || uv.y > (a)) ? 1u : 0u;

    // ShaderToy-style guard band: brackets after `>` are ordinary grouping.
    // (0.25 > 0.2 && 0.25 < 0.206 || 0.25 > 0.8 && 0.25 < 1.006) == false
    // CHECK: 0
    outputBuffer[index++] =
        (uv.x > ay && uv.x < ay + 0.006 || uv.x > (1.0 - ay) && uv.x < 1.0 - ay + 0.006)
        ? 1u
        : 0u;

    // Same expression shape through a pointer member access.
    // CHECK: 1
    float2* p = &uv;
    outputBuffer[index++] = (p->y < a || p->y > (a)) ? 1u : 0u;

    // Matrix swizzles check to a non-decl-ref expr as well.
    // _m11 = 0.4, so (0.4 < 0.5 || 0.4 > 0.5) == true
    // CHECK: 1
    float2x2 m = float2x2(0.1, 0.2, 0.3, 0.4);
    outputBuffer[index++] = (m._m11 < a || m._m11 > (a)) ? 1u : 0u;

    // Struct field member accesses (which check to a DeclRefExpr) keep working.
    // (0.4 < 0.5 || 0.4 > 0.5) == true
    // CHECK: 1
    Params prm;
    prm.lo = 0.4;
    outputBuffer[index++] = (prm.lo < a || prm.lo > (a)) ? 1u : 0u;

    // Member access through an interface-typed value opens the existential, whose
    // checked form comes back wrapped in a `let`; the comparisons must still parse
    // as comparisons. (0.75 < 0.5 || 0.75 > 0.5) == true
    // CHECK: 1
    VecHolder vh;
    vh.vv = float2(0.25, 0.75);
    IHasVec io = vh;
    outputBuffer[index++] = (io.v.y < a || io.v.y > (a)) ? 1u : 0u;

    // A genuine generic member application still parses as a generic app.
    // CHECK: 42
    GenHolder h;
    outputBuffer[index++] = uint(h.pick<42>());

    // ... including through a pointer member access.
    // CHECK: 7
    GenHolder* ph = &h;
    outputBuffer[index++] = uint(ph->pick<7>());
}
