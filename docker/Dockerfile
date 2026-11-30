# R environment of the MicrobiomeAnalyst RF

FROM rocker/r-ver:4.4.3@sha256:3dae5d2eeddf74f10e0a81fb6b7ae350295e288000304f438b844b2c1e00fe2c
COPY randomForest_4.7-1.2.tar.gz /tmp/
RUN echo "aad33227b648bad50412849d7e0fed00fd07f1d1d4a14fa015b4b9f939b04a11  /tmp/randomForest_4.7-1.2.tar.gz" \
        | sha256sum -c - \
    && R CMD INSTALL /tmp/randomForest_4.7-1.2.tar.gz \
    && rm /tmp/randomForest_4.7-1.2.tar.gz \
    && R -q -e "stopifnot(getRversion() == '4.4.3', packageVersion('randomForest') == '4.7.1.2')"
WORKDIR /work