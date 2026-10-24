#version 320 es

precision highp float;
precision highp int;

uniform highp sampler2D uSource;
uniform highp sampler2D uGridPositions;
uniform highp sampler2D uCellValidity;
uniform ivec2 uOutputSize;

layout(location = 0) out vec4 fragmentColor;

vec2 gridNode(ivec2 node) {
    return texelFetch(uGridPositions, node, 0).rg;
}

void main() {
    ivec2 gridSize = textureSize(uGridPositions, 0);
    vec2 outputPixel =
        vec2(gl_FragCoord.x - 0.5, float(uOutputSize.y) - gl_FragCoord.y - 0.5);
    vec2 pageUv = outputPixel / (vec2(uOutputSize) - vec2(1.0));
    vec2 lattice = pageUv * (vec2(gridSize) - vec2(1.0));
    ivec2 cell = clamp(ivec2(floor(lattice)), ivec2(0), gridSize - ivec2(2));
    vec2 fraction = lattice - vec2(cell);
    float cellValid = texelFetch(uCellValidity, cell, 0).r;

    if (cellValid < 0.5) {
        fragmentColor = vec4(1.0, 1.0, 1.0, 0.0);
        return;
    }

    vec2 topLeft = gridNode(cell);
    vec2 topRight = gridNode(cell + ivec2(1, 0));
    vec2 bottomLeft = gridNode(cell + ivec2(0, 1));
    vec2 bottomRight = gridNode(cell + ivec2(1, 1));
    vec2 sourcePixel = mix(mix(topLeft, topRight, fraction.x),
                           mix(bottomLeft, bottomRight, fraction.x), fraction.y);
    vec2 sourceSize = vec2(textureSize(uSource, 0));

    if (any(isnan(sourcePixel)) || any(isinf(sourcePixel)) ||
        any(lessThan(sourcePixel, vec2(0.0))) ||
        any(greaterThan(sourcePixel, sourceSize - vec2(1.0)))) {
        fragmentColor = vec4(1.0, 1.0, 1.0, 0.0);
        return;
    }

    vec2 derivativeX = mix(topRight - topLeft, bottomRight - bottomLeft, fraction.y);
    vec2 derivativeY = mix(bottomLeft - topLeft, bottomRight - topRight, fraction.x);
    derivativeX *= float(gridSize.x - 1) / float(uOutputSize.x - 1);

    // Source rows increase downward, while fragment coordinates increase upward.
    derivativeY *= -float(gridSize.y - 1) / float(uOutputSize.y - 1);
    vec2 sourceUv = (sourcePixel + vec2(0.5)) / sourceSize;
    vec3 color = textureGrad(uSource, sourceUv, derivativeX / sourceSize,
                             derivativeY / sourceSize)
                     .rgb;
    fragmentColor = vec4(color, 1.0);
}
