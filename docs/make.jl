using Documenter
using DocumenterCitations
using CellularAutomataInference

DocMeta.setdocmeta!(
    CellularAutomataInference, :DocTestSetup,
    :(using CellularAutomataInference);
    recursive = true
)

function tutorial_pages()
    dir = joinpath(@__DIR__, "src", "tutorials")
    isdir(dir) || return Pair{String, String}[]
    files = sort(filter(f -> endswith(f, ".md"), readdir(dir)))
    return map(files) do f
        title = f
        for line in eachline(joinpath(dir, f))
            m = match(r"^#\s+(.*)", line)
            if m !== nothing
                title = String(strip(m.captures[1]))
                break
            end
        end
        return title => "tutorials/" * f
    end
end

pages = Any["Home" => "index.md"]
tutorials = tutorial_pages()
isempty(tutorials) || push!(pages, "Tutorials" => tutorials)
append!(
    pages,
    Any[
        "API Reference" => "api.md",
        "References" => "references.md",
    ]
)

# Source links need a commit to point at. A checkout without commits (a fresh
# scaffold, a tarball) builds without them instead of failing.
has_commit = success(pipeline(`git -C $(@__DIR__) rev-parse HEAD`; stderr = devnull))
remote_kw = has_commit ?
    (; repo = Remotes.GitHub("ecorecipes", "CellularAutomataInference.jl")) :
    (; remotes = nothing)

# Bibliography for `[Key](@cite)` citations in docstrings and pages. The .bib is
# synced from the workspace-level docs/references.bib by scripts/sync_references.jl.
bib = CitationBibliography(
    joinpath(@__DIR__, "src", "references.bib");
    style = :authoryear
)

makedocs(;
    remote_kw...,
    modules = [CellularAutomataInference],
    sitename = "CellularAutomataInference.jl",
    authors = "Simon Frost",
    checkdocs = :exports,
    warnonly = false,
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://ecorecipes.github.io/CellularAutomataInference.jl",
        repolink = "https://github.com/ecorecipes/CellularAutomataInference.jl",
        edit_link = "main"
    ),
    pages = pages,
    plugins = [bib]
)

"--no-deploy" in ARGS || deploydocs(;
    repo = "github.com/ecorecipes/CellularAutomataInference.jl.git",
    devbranch = "main"
)
