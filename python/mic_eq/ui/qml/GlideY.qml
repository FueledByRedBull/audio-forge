// Glides a Flickable's contentY to a new place in a short ease-out, as a view moves itself (a
// control brought into view, a list's selection). A new target takes over from where the view
// is, with nothing queued behind it; the user taking hold of the view (a drag, a wheel turn, the
// scroll bar) ends the glide. Under reduced motion the view jumps.
import QtQuick

QtObject {
    id: glide
    required property Flickable view
    readonly property bool moving: motion.running
    // Where the view is headed, or where it is while it stays.
    readonly property real destination: motion.running ? motion.to : view.contentY
    function to(y: real) {
        motion.stop()
        if (Look.reducedMotion) {
            view.contentY = y
            return
        }
        motion.from = view.contentY
        motion.to = y
        motion.start()
    }
    function stop() {
        motion.stop()
    }
    readonly property NumberAnimation motion: NumberAnimation {
        id: motion
        target: glide.view
        property: "contentY"
        duration: Look.movement(Look.t.motionScroll)
        easing.type: Easing.OutCubic
    }
    readonly property Connections hold: Connections {
        target: glide.view
        function onMovementStarted() {
            motion.stop()
        }
    }
    readonly property Connections reduced: Connections {
        target: Look
        function onReducedMotionChanged() {
            if (Look.reducedMotion && motion.running) {
                const dest = motion.to
                motion.stop()
                glide.view.contentY = dest
            }
        }
    }
}
