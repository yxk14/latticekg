# Registering https://w3id.org/latticekg

The ontology already uses the namespace `https://w3id.org/latticekg#`. Registering it makes those IRIs resolve.
w3id.org is run through pull requests on GitHub; a maintainer usually merges within a few days.

1. Put the `latticekg` package in a public GitHub repository named `latticekg` (the ontology must be at
   `ontology/latticekg.ttl` on the `main` branch). Tag the release `v0.2`.
2. In `w3id/latticekg/.htaccess` and `README.md`, replace every `GITHUB_USER` with your GitHub account name.
3. Fork https://github.com/perma-id/w3id.org, copy the folder `w3id/latticekg/` to the root of your fork,
   commit, and open a pull request titled "Add latticekg".
4. After it is merged, check: `curl -I -H "Accept: text/turtle" https://w3id.org/latticekg` should answer
   `303` with a `Location:` pointing at your `latticekg.ttl`.
5. Optional: enable GitHub Pages on the repository so browser requests land on a documentation page.

Until then the IRIs work as identifiers; they just do not resolve.
