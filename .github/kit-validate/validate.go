// Package validate checks the Claude Code config of a repo: settings JSON,
// agent/skill/rule frontmatter, and the rule length limit.
package main

import (
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"go.yaml.in/yaml/v3"
)

// MaxRuleLines is the hard limit from .claude/rules/workflow (rules ≤60 lines).
const MaxRuleLines = 60

// Problem is one validation failure, tied to a file.
type Problem struct {
	File string
	Msg  string
}

// GitHub renders this format as an inline annotation in CI.
func (p Problem) String() string { return fmt.Sprintf("::error file=%s::%s", p.File, p.Msg) }

// Repo validates the .claude/ config under root. Paths in problems are relative to root.
func Repo(root string) ([]Problem, error) {
	var probs []Problem
	add := func(f, format string, a ...any) { probs = append(probs, Problem{f, fmt.Sprintf(format, a...)}) }

	settings := ".claude/settings.json"
	if b, err := os.ReadFile(filepath.Join(root, settings)); err != nil {
		add(settings, "cannot read: %v", err)
	} else if !json.Valid(b) {
		add(settings, "invalid JSON")
	}

	agents, _ := filepath.Glob(filepath.Join(root, ".claude/agents/*.md"))
	skills, _ := filepath.Glob(filepath.Join(root, ".claude/skills/*/SKILL.md"))
	rules, err := markdownUnder(filepath.Join(root, ".claude/rules"))
	if err != nil {
		return nil, err
	}

	check := func(path string, needName bool) error {
		rel, _ := filepath.Rel(root, path)
		b, err := os.ReadFile(path)
		if err != nil {
			return fmt.Errorf("read %s: %w", rel, err)
		}
		front, ok := frontmatter(string(b))
		if !ok {
			return nil
		}
		var fm map[string]any
		if err := yaml.Unmarshal([]byte(front), &fm); err != nil {
			add(rel, "invalid YAML frontmatter: %v", err)
			return nil
		}
		if needName && (isEmpty(fm["name"]) || isEmpty(fm["description"])) {
			add(rel, "missing name or description")
		}
		return nil
	}
	for _, f := range append(agents, skills...) {
		if err := check(f, true); err != nil {
			return nil, err
		}
	}
	for _, f := range rules {
		if err := check(f, false); err != nil {
			return nil, err
		}
		b, _ := os.ReadFile(f)
		if n := strings.Count(string(b), "\n"); n > MaxRuleLines {
			rel, _ := filepath.Rel(root, f)
			add(rel, "rule has %d lines (max %d)", n, MaxRuleLines)
		}
	}
	return probs, nil
}

// frontmatter returns the YAML between a leading "---" line and the next "---" line.
func frontmatter(s string) (string, bool) {
	if !strings.HasPrefix(s, "---\n") {
		return "", false
	}
	end := strings.Index(s[4:], "\n---\n")
	if end < 0 {
		return "", false
	}
	return s[4 : 4+end], true
}

func isEmpty(v any) bool {
	s, ok := v.(string)
	return v == nil || (ok && strings.TrimSpace(s) == "")
}

func markdownUnder(dir string) ([]string, error) {
	var out []string
	err := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() && strings.HasSuffix(p, ".md") {
			out = append(out, p)
		}
		return err
	})
	if err != nil && !os.IsNotExist(err) {
		return nil, fmt.Errorf("walk %s: %w", dir, err)
	}
	return out, nil
}
