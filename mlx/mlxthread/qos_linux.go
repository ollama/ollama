package mlxthread

import "golang.org/x/sys/unix"

// raiseQoS asks the scheduler to treat the calling thread as latency
// critical. The MLX worker builds and submits every GPU command buffer, so a
// token's latency includes its CPU time. A minimum utilization clamp at the
// maximum makes energy-aware scheduling favour big cores for the thread and
// lets schedutil run it at full frequency, much as macOS's user-interactive
// QoS class does. It keeps the thread's policy and nice value. Errors, such
// as on kernels built without utilization clamping, are ignored.
func raiseQoS() { _ = clampUtilizationMin() }

// maxUtilization is SCHED_CAPACITY_SCALE, the top of the clamp range.
const maxUtilization = 1024

func clampUtilizationMin() error {
	attr := unix.SchedAttr{
		Flags:    unix.SCHED_FLAG_KEEP_ALL | unix.SCHED_FLAG_UTIL_CLAMP_MIN,
		Util_min: maxUtilization,
	}
	return unix.SchedSetAttr(0, &attr, 0)
}
