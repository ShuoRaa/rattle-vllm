FROM scratch
WORKDIR /model
COPY engine /engine
USER 65532:65532
ENTRYPOINT ["/engine", "--serve"]
CMD ["--slots", "2"]
