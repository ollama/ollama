package mlx

// #include "generated.h"
import "C"

import (
	"errors"
	"fmt"
	"log/slog"
	"strconv"

	"github.com/ollama/ollama/ml"
)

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

// ID identifies this GPU in the backend's visible-device order.
// Device properties and memory observations belong to discover.
// Non-GPU devices and unknown backends return errors.ErrUnsupported.
func (d Device) ID() (ml.DeviceID, error) {
	var kind C.mlx_device_type
	if err := mlxError(C.mlx_device_get_type(&kind, d.ctx)); err != nil {
		return ml.DeviceID{}, err
	}
	if kind != C.MLX_GPU {
		return ml.DeviceID{}, fmt.Errorf("%w: selected MLX device is not a GPU", errors.ErrUnsupported)
	}
	var index C.int
	if err := mlxError(C.mlx_device_get_index(&index, d.ctx)); err != nil {
		return ml.DeviceID{}, err
	}
	device := ml.DeviceID{ID: strconv.Itoa(int(index))}
	switch {
	case MetalIsAvailable():
		device.Library = "Metal"
	case CUDAIsAvailable():
		device.Library = "CUDA"
	default:
		return ml.DeviceID{}, fmt.Errorf("%w: selected MLX GPU backend is unknown", errors.ErrUnsupported)
	}
	return device, nil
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

func (s Stream) LogValue() slog.Value {
	str := mlxCheck(C.mlx_string_new())
	mlxCheck(C.mlx_stream_tostring(&str, s.ctx))
	defer freeString(str)
	return slog.StringValue(C.GoString(mlxCheck(C.mlx_string_data(str))))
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
