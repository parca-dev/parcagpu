// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

// testagent stands in for parca-agent in shell tests: it controls one
// parcagpu process over procctl, writes a configuration with the given
// feature bits, prints "acked" once parcagpu acknowledges it, and keeps the
// lease until the process exits. Features are agent-only (no environment
// variable), so this is how a script turns one on.
//
//	testagent -pid 1234 -features 0x2
package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"flag"
	"fmt"
	"os"
	"strconv"
	"syscall"
	"time"

	"github.com/parca-dev/procctl"
)

// config mirrors struct parcagpu_ctl_config in src/parcagpu_ctl.h: 32 words,
// features is the seventh.
type config struct {
	Words [32]uint32
}

func main() {
	pid := flag.Int("pid", 0, "process to control")
	features := flag.String("features", "0", "PARCAGPU_FEATURE_* bits")
	flag.Parse()
	f, err := strconv.ParseUint(*features, 0, 32)
	if *pid <= 0 || err != nil {
		fmt.Fprintln(os.Stderr, "usage: testagent -pid PID -features BITS")
		os.Exit(2)
	}

	reg, err := procctl.NewRegistry(procctl.RegistryOptions{
		Consumer: "parcagpu", RescanInterval: 100 * time.Millisecond, Lease: time.Second,
	})
	if err != nil {
		fail(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() { _ = reg.Run(ctx) }()
	defer reg.Close()

	var c *procctl.Client
	for deadline := time.Now().Add(10 * time.Second); c == nil; time.Sleep(50 * time.Millisecond) {
		if time.Now().After(deadline) {
			fail(fmt.Errorf("pid %d: no parcagpu region", *pid))
		}
		for _, cl := range reg.Clients() {
			if cl.Info().HostPID == *pid {
				c = cl
			}
		}
	}

	var cfg config
	cfg.Words[6] = uint32(f)
	var b bytes.Buffer
	_ = binary.Write(&b, binary.LittleEndian, cfg)
	gen, err := c.Write(b.Bytes())
	if err != nil {
		fail(err)
	}
	actx, acancel := context.WithTimeout(ctx, 5*time.Second)
	defer acancel()
	if err := c.WaitAck(actx, gen); err != nil {
		fail(fmt.Errorf("not acked: %w", err))
	}
	fmt.Println("acked")

	// Heartbeats go on in reg.Run while the process lives.
	for syscall.Kill(*pid, 0) == nil {
		time.Sleep(100 * time.Millisecond)
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "testagent:", err)
	os.Exit(1)
}
