package mlxthread

// #include <pthread/qos.h>
import "C"

// raiseQoS marks the calling thread as user-interactive work. The MLX worker
// builds and submits every GPU command buffer, so a token's latency includes
// its CPU time; without a QoS class, macOS may run it on efficiency cores.
func raiseQoS() {
	if probeNoQoS { // PROBE switch
		return
	}
	C.pthread_set_qos_class_self_np(C.QOS_CLASS_USER_INTERACTIVE, 0)
}
