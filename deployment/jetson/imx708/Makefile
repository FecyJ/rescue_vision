# Native build only. This file intentionally has no install/load target.
ifneq ($(KERNELRELEASE),)
obj-m += nv_imx708.o
obj-m += dw9807-vcm.o
ccflags-y += -I$(NVIDIA_OOT)/include
else
KDIR ?= /lib/modules/$(shell uname -r)/build
NVIDIA_OOT ?= /usr/src/nvidia/nvidia-oot
.PHONY: all check
all:
	$(MAKE) -C $(KDIR) M=$(CURDIR) NVIDIA_OOT=$(NVIDIA_OOT) KBUILD_EXTRA_SYMBOLS=$(NVIDIA_OOT)/Module.symvers modules
check:
	$(CC) -std=c11 -Wall -Wextra -Werror -I. timing_test.c -o timing_test
	./timing_test
endif
