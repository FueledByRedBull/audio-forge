// What every scene of the app shares: the theme tokens the host passes in as the `theme`
// context property (quick_scene.load_scene), and the text sizes that follow the app font.
pragma Singleton
import QtQuick

QtObject {
    id: look
    readonly property var t: theme
    readonly property bool hasIcons: t.iconFont !== ""
    readonly property bool reducedMotion: t.reducedMotion
    // Opacity for disabled controls outside high-contrast mode (high contrast keeps full opacity
    // and uses dedicated disabled palette tokens instead).
    readonly property real disabledOpacity: 0.45
    function controlOpacity(enabled: bool): real {
        return enabled || t.highContrast ? 1 : disabledOpacity
    }
    function hcDisabled(enabled: bool): bool {
        return !enabled && t.highContrast
    }
    // Shared adapters for action/command proxy objects passed to buttons and switches.
    function proxyEnabled(proxy, fallback: bool): bool {
        return proxy ? proxy.enabled : fallback
    }
    function proxyText(proxy): string {
        return proxy ? proxy.text : ""
    }
    function proxyChecked(proxy): bool {
        return proxy ? proxy.checked : false
    }
    function proxyTip(proxy): string {
        return proxy ? proxy.toolTip : ""
    }
    function proxyName(proxy, fallback: string): string {
        return proxy && proxy.name ? proxy.name : fallback
    }
    // The check drawn wherever something passed, on LineIcon's 12-unit grid.
    readonly property string checkPath: "M2.5 6.5L5 9l4.5-5.5"
    // The fill of a raised control in the top bar, lit from above; one object every such
    // control shares, so a control that is not raised makes none.
    readonly property Gradient raisedFill: Gradient {
        GradientStop { position: 0; color: look.t.toolbar_control_top }
        GradientStop { position: 1; color: look.t.toolbar_control_bottom }
    }
    // Under reduced motion nothing moves; only fades run, at the theme's own fade length.
    function movement(ms: int): int {
        return reducedMotion ? 0 : ms
    }
    // The state a status proxy reports; one that reports none, or no proxy, reads as idle.
    function statusState(proxy): string {
        return proxy && proxy.state !== "" ? proxy.state : "idle"
    }
    // The colours of a state; idle's for a state the theme lacks.
    function statusSurface(state: string): color {
        return t["status_" + state + "_surface"] ?? t.status_idle_surface
    }
    function statusBorder(state: string): color {
        return t["status_" + state + "_border"] ?? t.status_idle_border
    }
    function statusText(state: string): color {
        return t["status_" + state + "_text"] ?? t.status_idle_text
    }
    // The sizes of text, in pixels, follow the app font (9 pt is the scale as written).
    // Text that carries information never drops below the floor; only ticks and keycaps
    // use the smaller tick size.
    readonly property real zoom: Application.font.pointSize > 0 ? Application.font.pointSize / 9 : 1
    function scaled(px: real, floor: int): int {
        return Math.max(floor, Math.round(px * zoom))
    }
    readonly property int fsTick: scaled(t.typeTick, t.typeTick)
    readonly property int fsCaption: scaled(t.typeScale.caption, t.typeFloor)
    readonly property int fsBody: scaled(t.typeScale.body, t.typeFloor)
    readonly property int fsLead: scaled(t.typeScale.lead, t.typeFloor)
    readonly property int fsHeading: scaled(t.typeScale.heading, t.typeFloor)
    readonly property int fsTitle: scaled(t.typeScale.title, t.typeFloor)
    readonly property int fsDisplay: scaled(t.typeScale.display, t.typeFloor)
    // The size tier of text of `px` pixels, the largest tier it reaches.
    function tier(px: real): string {
        if (px >= fsDisplay)
            return "display"
        if (px >= fsTitle)
            return "title"
        if (px >= fsHeading)
            return "heading"
        if (px >= fsLead)
            return "lead"
        return px > fsCaption ? "body" : "caption"
    }
    // Letter spacing in pixels: the tier's tracking in em, so it follows the text size and zoom.
    function tracking(px: real): real {
        return px * t.typeTracking[tier(px)]
    }
    // The same for uppercase text, which needs room at every size.
    function capsTracking(px: real): real {
        return px * t.typeTracking.caps
    }
    // The line height, as a multiple of the size, of text of `px` pixels that wraps: tight for
    // headings, open for running text. One-line text keeps its natural height (leading 1).
    function leading(px: real): real {
        return px >= fsHeading ? t.typeLeading.heading : t.typeLeading.body
    }
    // The face of title and display text: Windows' display cut where installed, else the app font.
    readonly property string displayFamily: t.displayFont !== "" ? t.displayFont : Application.font.family
}
