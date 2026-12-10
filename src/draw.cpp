#include "draw.h"

#include <cmath>
#include <vector>

namespace {

SDL_Vertex vtx(float x, float y, SDL_Color c) { return SDL_Vertex{{x, y}, c, {0, 0}}; }

// フォント依存を増やさないため、時刻表示に必要な文字だけを 3x5 ドットで持つ
const unsigned char* glyph(char ch) {
    static const unsigned char digits[10][5] = {
        {7, 5, 5, 5, 7}, {2, 6, 2, 2, 7}, {7, 1, 7, 4, 7}, {7, 1, 7, 1, 7}, {5, 5, 7, 1, 1},
        {7, 4, 7, 1, 7}, {7, 4, 7, 5, 7}, {7, 1, 1, 1, 1}, {7, 5, 7, 5, 7}, {7, 5, 7, 1, 7},
    };
    static const unsigned char colon[5] = {0, 2, 0, 2, 0};
    static const unsigned char slash[5] = {1, 1, 2, 4, 4};
    if (ch >= '0' && ch <= '9') return digits[ch - '0'];
    if (ch == ':') return colon;
    if (ch == '/') return slash;
    return nullptr;
}

}  // namespace

void fillRect(SDL_Renderer* r, const SDL_FRect& rc, SDL_Color c) {
    SDL_SetRenderDrawColor(r, c.r, c.g, c.b, c.a);
    SDL_RenderFillRectF(r, &rc);
}

void fillTriangle(SDL_Renderer* r, SDL_FPoint a, SDL_FPoint b, SDL_FPoint c, SDL_Color col) {
    SDL_Vertex v[3] = {vtx(a.x, a.y, col), vtx(b.x, b.y, col), vtx(c.x, c.y, col)};
    SDL_RenderGeometry(r, nullptr, v, 3, nullptr, 0);
}

void fillCircle(SDL_Renderer* r, float cx, float cy, float radius, SDL_Color c) {
    constexpr int kSeg = 24;
    std::vector<SDL_Vertex> v;
    v.reserve(kSeg * 3);
    for (int i = 0; i < kSeg; ++i) {
        float a0 = float(i) / kSeg * 2.0f * float(M_PI);
        float a1 = float(i + 1) / kSeg * 2.0f * float(M_PI);
        v.push_back(vtx(cx, cy, c));
        v.push_back(vtx(cx + std::cos(a0) * radius, cy + std::sin(a0) * radius, c));
        v.push_back(vtx(cx + std::cos(a1) * radius, cy + std::sin(a1) * radius, c));
    }
    SDL_RenderGeometry(r, nullptr, v.data(), int(v.size()), nullptr, 0);
}

void thickLine(SDL_Renderer* r, float x1, float y1, float x2, float y2, float w, SDL_Color c) {
    float dx = x2 - x1, dy = y2 - y1;
    float len = std::sqrt(dx * dx + dy * dy);
    if (len <= 0.0f) return;
    float nx = -dy / len * w * 0.5f, ny = dx / len * w * 0.5f;
    SDL_Vertex v[6] = {
        vtx(x1 + nx, y1 + ny, c), vtx(x2 + nx, y2 + ny, c), vtx(x2 - nx, y2 - ny, c),
        vtx(x1 + nx, y1 + ny, c), vtx(x2 - nx, y2 - ny, c), vtx(x1 - nx, y1 - ny, c),
    };
    SDL_RenderGeometry(r, nullptr, v, 6, nullptr, 0);
}

float textWidth(const std::string& s, float scale) {
    return s.empty() ? 0.0f : (float(s.size()) * 4.0f - 1.0f) * scale;
}

void drawText(SDL_Renderer* r, float x, float y, float scale, const std::string& s, SDL_Color c) {
    SDL_SetRenderDrawColor(r, c.r, c.g, c.b, c.a);
    for (char ch : s) {
        if (const unsigned char* g = glyph(ch)) {
            for (int row = 0; row < 5; ++row) {
                for (int col = 0; col < 3; ++col) {
                    if (g[row] & (4 >> col)) {
                        SDL_FRect px{x + col * scale, y + row * scale, scale, scale};
                        SDL_RenderFillRectF(r, &px);
                    }
                }
            }
        }
        x += 4.0f * scale;
    }
}
