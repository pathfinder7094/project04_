"""SK TMAP OpenAPI adapter (POI search + car route, WGS84GEO). No fake fallback: failures raise TmapError."""

import os
import time
from collections.abc import Callable
from typing import Any

import httpx

from tracing import Store

POI_URL = "https://apis.openapi.sk.com/tmap/pois"
ROUTE_URL = "https://apis.openapi.sk.com/tmap/routes"


def app_key() -> str | None:
    """TMAP_APP_KEY, or None when unset or still the .env.example placeholder."""
    key = os.getenv("TMAP_APP_KEY", "").strip()
    return key if key and key != "your_tmap_app_key_here" else None


class TmapError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


Parse = Callable[[dict], tuple[Any, dict]]


async def _call(
    client: httpx.AsyncClient,
    store: Store,
    *,
    api: str,
    method: str,
    url: str,
    app_key: str,
    trace_id: str,
    session_id: str,
    params: dict[str, str],
    parse: Parse,
    body: dict[str, str] | None = None,
) -> tuple[Any, dict]:
    """One TMAP request, recorded exactly once with usage and either a response summary or an error."""
    headers = {"appKey": app_key, "Accept": "application/json"}
    request = client.build_request(method, url, headers=headers, params=params, json=body)
    record: dict[str, Any] = {
        "session_id": session_id,
        "api": api,
        "method": method,
        "endpoint": url,
        "keyword": params.get("searchKeyword"),
        "request_bytes": len(str(request.url).encode()) + len(request.content),
        "request_payload": {"headers": headers, "params": params, "body": body},
    }
    t0 = time.perf_counter()

    def finish(status_code: int | None, response_bytes: int, **outcome: Any) -> dict:
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return store.record("tmap_call", trace_id, {**record, "status_code": status_code, "response_bytes": response_bytes, "latency_ms": latency_ms, **outcome})

    try:
        resp = await client.send(request)
    except httpx.HTTPError as exc:
        finish(None, 0, succeeded=False, error=type(exc).__name__)
        raise TmapError(502, f"TMAP {api} 연결 실패 ({type(exc).__name__})") from exc

    size = len(resp.content)
    if resp.status_code != 200:
        error = TmapError(404, f"TMAP {api}: 검색 결과 없음") if resp.status_code == 204 else TmapError(502, f"TMAP {api} 실패 (upstream HTTP {resp.status_code})")
        finish(resp.status_code, size, succeeded=False, error=error.detail)
        raise error
    try:
        result, summary = parse(resp.json())
    except TmapError as error:
        finish(resp.status_code, size, succeeded=False, error=error.detail)
        raise
    return result, finish(resp.status_code, size, succeeded=True, response_summary=summary)


def _parse_poi(keyword: str) -> Parse:
    def parse(data: dict) -> tuple[dict, dict]:
        pois = data.get("searchPoiInfo", {}).get("pois", {}).get("poi", [])
        if not pois:
            raise TmapError(404, f"'{keyword}' 장소를 찾을 수 없습니다.")
        top = pois[0]
        lat = top.get("noorLat") or top.get("frontLat")
        lng = top.get("noorLon") or top.get("frontLon")
        if lat is None or lng is None:
            raise TmapError(502, f"'{keyword}' 좌표를 파싱할 수 없습니다.")
        biz = [str(top.get(f) or "").replace("\\/", "/").strip() for f in ("upperBizName", "middleBizName", "lowerBizName")]
        poi = {"name": top.get("name") or keyword, "lat": float(lat), "lng": float(lng), "poi_id": str(top.get("id") or ""), "biz_category": [b for b in biz if b]}
        return poi, {"keyword": keyword, "candidates": len(pois), **poi}

    return parse


POI_FIELDS = ("id", "name", "upperAddrName", "middleAddrName", "lowerAddrName", "detailAddrName", "roadName", "firstBuildNo",
              "upperBizName", "middleBizName", "lowerBizName", "telNo")


def _parse_pois(keyword: str, count: int) -> Parse:
    def parse(data: dict) -> tuple[list[dict], dict]:
        pois = data.get("searchPoiInfo", {}).get("pois", {}).get("poi", [])
        found: dict[str, dict] = {}
        for p in pois[:count]:
            # TMAP lists a POI's sub-facilities (navSeq 2+, e.g. its parking lot) under the same id: one citation per id
            if p.get("id") and p.get("name") and p["id"] not in found:
                # biz names arrive with a literal "\/" even after JSON decoding ("기업\/단체")
                found[p["id"]] = {f: str(p.get(f) or "").replace("\\/", "/").strip() for f in POI_FIELDS}
        found = list(found.values())
        if not found:
            raise TmapError(404, f"'{keyword}' 장소를 찾을 수 없습니다.")
        return found, {"keyword": keyword, "candidates": len(pois), "returned": [p["name"] for p in found]}

    return parse


async def poi_search(client: httpx.AsyncClient, store: Store, key: str, keyword: str, trace_id: str, count: int = 3) -> list[dict]:
    """Top TMAP POIs as their raw response fields (fixed_retry evidence); no result or any failure raises TmapError."""
    params = {"version": "1", "count": str(count), "searchKeyword": keyword, "reqCoordType": "WGS84GEO", "resCoordType": "WGS84GEO"}
    pois, _ = await _call(client, store, api="POI", method="GET", url=POI_URL, app_key=key, trace_id=trace_id, session_id="evidence",
                          params=params, parse=_parse_pois(keyword, count))
    return pois


def _parse_route(data: dict) -> tuple[dict, dict]:
    features = data.get("features", [])
    total_time = total_distance = 0
    coordinates: list[list[float]] = []
    for feature in features:
        props = feature.get("properties", {})
        total_time = total_time or int(props.get("totalTime", 0))
        total_distance = total_distance or int(props.get("totalDistance", 0))
        geom = feature.get("geometry", {})
        if geom.get("type") == "LineString":
            for lng, lat, *_ in geom.get("coordinates", []):
                point = [float(lat), float(lng)]
                if not coordinates or coordinates[-1] != point:
                    coordinates.append(point)
    if not coordinates:
        raise TmapError(502, "TMAP 경로 응답에 LineString 좌표가 없습니다.")
    route = {"coordinates": coordinates, "totalTime": total_time, "totalDistance": total_distance}
    summary = {"totalTime": total_time, "totalDistance": total_distance, "features": len(features), "vertices": len(coordinates), "first": coordinates[0], "last": coordinates[-1]}
    return route, summary


async def route(client: httpx.AsyncClient, store: Store, app_key: str, start_name: str, end_name: str, session_id: str, trace_id: str) -> dict:
    """Returns coordinates as [lat, lng] pairs plus totalTime (s), totalDistance (m) and summed TMAP usage."""
    common = {"app_key": app_key, "trace_id": trace_id, "session_id": session_id}
    poi = {"api": "POI", "method": "GET", "url": POI_URL}
    poi_params = {"version": "1", "count": "1", "reqCoordType": "WGS84GEO", "resCoordType": "WGS84GEO"}
    start, start_usage = await _call(client, store, **poi, **common, params={**poi_params, "searchKeyword": start_name}, parse=_parse_poi(start_name))
    end, end_usage = await _call(client, store, **poi, **common, params={**poi_params, "searchKeyword": end_name}, parse=_parse_poi(end_name))
    body = {
        "startX": str(start["lng"]),
        "startY": str(start["lat"]),
        "endX": str(end["lng"]),
        "endY": str(end["lat"]),
        "reqCoordType": "WGS84GEO",
        "resCoordType": "WGS84GEO",
        "searchOption": "0",
    }
    path, route_usage = await _call(client, store, api="ROUTE", method="POST", url=ROUTE_URL, **common, params={"version": "1"}, body=body, parse=_parse_route)

    calls = (start_usage, end_usage, route_usage)
    return {
        "start": start,
        "end": end,
        "end_poi": {"name": end["name"], "poi_id": end["poi_id"], "biz_category": end["biz_category"]},
        **path,
        "usage": {
            "request_bytes": sum(c["request_bytes"] for c in calls),
            "response_bytes": sum(c["response_bytes"] for c in calls),
            "latency_ms": round(sum(c["latency_ms"] for c in calls), 2),
        },
    }
