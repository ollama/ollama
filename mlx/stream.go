package mlx

// #include "generated.h"
import "C"

import "log/slog"

type Device struct {
	ctx C.mlx_device
}

func (d Device) LogValue() slog.Value {
	str := mlxCheck(C.mlx_string_new())
	mlxCheck(C.mlx_device_tostring(&str, d.ctx))
	defer freeString(str)
	return slog.StringValue(C.GoString(mlxCheck(C.mlx_string_data(str))))
}

var (
	defaultDevice    Device
	defaultDeviceSet bool
	defaultStream    Stream
	defaultStreamSet bool
)

func resetDefaultStreamCache() {
	defaultDeviceSet = false
	defaultStreamSet = false
}

func DefaultDevice() Device {
	if !defaultDeviceSet {
		d := mlxCheck(C.mlx_device_new())
		mlxCheck(C.mlx_get_default_device(&d))
		defaultDevice = Device{d}
		defaultDeviceSet = true
	}

	return defaultDevice
}

// GPUIsAvailable returns true if a GPU device is available.
func GPUIsAvailable() bool {
	dev := mlxCheck(C.mlx_device_new_type(C.MLX_GPU, 0))
	defer freeDevice(dev)
	var avail C.bool
	mlxCheck(C.mlx_device_is_available(&avail, dev))
	return bool(avail)
}

// SetDefaultDeviceGPU sets the default MLX device to GPU.
func SetDefaultDeviceGPU() {
	dev := mlxCheck(C.mlx_device_new_type(C.MLX_GPU, 0))
	mlxCheck(C.mlx_set_default_device(dev))
	freeDevice(dev)
	resetDefaultStreamCache()
}

type Stream struct {
	ctx C.mlx_stream
}

// Synchronize waits for submitted work and its completion handlers on the stream.
func (s Stream) Synchronize() {
	mlxCheck(C.mlx_synchronize(s.ctx))
}

// ClearStreams releases the current thread's streams before that thread exits.
// Call it on the owning MLX thread after releasing its arrays.
func ClearStreams() {
	mlxCheck(C.mlx_clear_streams())
	resetDefaultStreamCache()
}

func (s Stream) LogValue() slog.Value {
	str := mlxCheck(C.mlx_string_new())
	mlxCheck(C.mlx_stream_tostring(&str, s.ctx))
	defer freeString(str)
	return slog.StringValue(C.GoString(mlxCheck(C.mlx_string_data(str))))
}

// streamCount observes registration without creating a default stream.
func streamCount() int {
	streams := mlxCheck(C.mlx_vector_stream_new())
	defer func() { mlxCheck(C.mlx_vector_stream_free(streams)) }()
	mlxCheck(C.mlx_get_streams(&streams))
	return int(mlxCheck(C.mlx_vector_stream_size(streams)))
}

func DefaultStream() Stream {
	if !defaultStreamSet {
		s := mlxCheck(C.mlx_stream_new())
		mlxCheck(C.mlx_get_default_stream(&s, DefaultDevice().ctx))
		defaultStream = Stream{s}
		defaultStreamSet = true
	}

	return defaultStream
}
