#pragma once

#include <SDL.h>

#include <string>

/// 塗りつぶし矩形を描く。
void fillRect(SDL_Renderer* r, const SDL_FRect& rc, SDL_Color c);
/// 塗りつぶし三角形を描く。
void fillTriangle(SDL_Renderer* r, SDL_FPoint a, SDL_FPoint b, SDL_FPoint c, SDL_Color col);
/// 塗りつぶし円を描く。
void fillCircle(SDL_Renderer* r, float cx, float cy, float radius, SDL_Color c);
/// 太さ w の線分を描く。
void thickLine(SDL_Renderer* r, float x1, float y1, float x2, float y2, float w, SDL_Color c);
/// drawText で描いたときの文字列幅。
float textWidth(const std::string& s, float scale);
/// 数字と ":" "/" " " だけを扱う簡易ビットマップ文字を描く。
void drawText(SDL_Renderer* r, float x, float y, float scale, const std::string& s, SDL_Color c);
