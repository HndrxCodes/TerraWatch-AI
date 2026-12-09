"""pydeck map used by the risk and history pages (Carto basemap by default, no token needed)."""

TOOLTIP = {"html": "<b>Cell {cell_id}</b><br/>{prob_pct}<br/>Category: {risk_category}<br/>Observed in the next 7 days: {observed}",
           "style": {"fontSize": "12px"}}


def polygon_deck(records, outline=None):
    import pydeck as pdk
    layers = [pdk.Layer("PolygonLayer", data=records, get_polygon="polygon", get_fill_color="color",
                        get_line_color=[110, 110, 110, 120], line_width_min_pixels=1, stroked=True, filled=True, pickable=True)]
    if outline:
        layers.append(pdk.Layer("GeoJsonLayer", data=outline, stroked=True, filled=False,
                                get_line_color=[0, 0, 0, 255], line_width_min_pixels=2))
    return pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(latitude=-3.3, longitude=104.1, zoom=6.2),
                    tooltip=TOOLTIP, map_style=None)


def legend_html():
    from dashboard.logic import CAT_RGB, RISK_LABELS
    chips = "".join(f'<span style="background:rgb{CAT_RGB[k]};padding:2px 8px;margin-right:6px;border-radius:3px;font-size:12px">{k}</span>'
                    for k in RISK_LABELS)
    return f"<div>{chips}</div>"
